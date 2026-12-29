"""Service network design as set partitioning.

Every gateway must be served by exactly one option. An option covers one to three gateways and is one of:
  air      planes from the hub to one gateway
  air2     a plane that stops at two gateways on one rotation
  truck    trucks straight from the hub
  truck2   one truck route that serves two gateways
  feeder   one or two small gateways are trucked to a neighbour, and their freight joins its planes
The plan (which option) stays fixed all period; the number of flights and trucks follows each month's volume.
"""
import itertools, math, time
from dataclasses import dataclass
import numpy as np

EPS = 1e-9


@dataclass(frozen=True)
class Option:
    kind: str
    gates: tuple      # gateway indices, sorted
    detail: tuple     # stop order, or (anchor, feeders)
    usd_day: float    # average cost per operating day over the months
    co2_t_day: float
    block_h_day: float
    truck_mi_day: float
    truck_h: float    # longest road leg


class Costs:
    def __init__(self, net, p, fuel_only=False):
        self.net, self.p = net, p
        self.types = [((0.0 if fuel_only else usd) + gal * p.jet_usd_gal, gal * p.jet_kg_gal / 1000, cap) for _, usd, gal, cap in p.air]
        self.out, self.inn = net.out_t * p.peak, net.in_t * p.peak
        self.cache = {}

    def fleet(self, load, hours):
        """Cheapest mix of planes that carries the load. Returns usd, co2 t, block hours for one day."""
        key = (round(load, 3), round(hours, 4))
        if key in self.cache:
            return self.cache[key]
        best = None
        (u1, c1, k1), (u2, c2, k2) = self.types
        for big in range(math.ceil(load / k2 - EPS) + 1):
            small = max(0, math.ceil((load - big * k2) / k1 - EPS))
            if big + small == 0:
                small = 1 if load > EPS else 0
            v = (hours * (big * u2 + small * u1), hours * (big * c2 + small * c1), hours * (big + small))
            if best is None or v[0] < best[0] - EPS:
                best = v
        self.cache[key] = best
        return best

    def block(self, i, j):
        return self.net.a + self.net.b * self.net.air_mi[i, j]

    def _air(self, kind, gates, detail, peak_leg, hours, truck=(0.0, 0.0, 0.0)):
        f = np.array([self.fleet(float(l), hours) for l in peak_leg]).mean(0)
        return Option(kind, gates, detail, f[0] + truck[0], f[1] + truck[1], f[2], truck[2], 0.0)

    def trucks(self, load, round_miles):
        n = np.ceil(np.asarray(load) / self.p.truck_t - EPS)
        mi = float((n * round_miles).mean())
        return mi * self.p.truck_usd_mile, mi / self.p.truck_mpg * self.p.diesel_kg_gal / 1000, mi

    def direct_air(self, g):
        return self._air("air", (g,), (g,), np.maximum(self.out[g], self.inn[g]), 2 * self.block(0, g + 1))

    def two_stop_air(self, g, h):
        best = None
        for a, b in ((g, h), (h, g)):
            legs = np.maximum.reduce([self.out[a] + self.out[b], self.out[b] + self.inn[a], self.inn[a] + self.inn[b]])
            hours = self.block(0, a + 1) + self.block(a + 1, b + 1) + self.block(b + 1, 0) + self.p.stop_h
            o = self._air("air2", tuple(sorted((g, h))), (a, b), legs, hours)
            best = o if best is None or o.usd_day < best.usd_day else best
        return best

    def truck_direct(self, g):
        h = self.net.road_mi[0, g + 1] / self.p.truck_mph
        if h > self.p.max_truck_h:
            return None
        u, c, m = self.trucks(np.maximum(self.out[g], self.inn[g]), 2 * self.net.road_mi[0, g + 1])
        return Option("truck", (g,), (g,), u, c, 0.0, m, h)

    def truck_two(self, g, h):
        best = None
        R = self.net.road_mi
        for a, b in ((g, h), (h, g)):
            one_way = R[0, a + 1] + R[a + 1, b + 1]
            hrs = one_way / self.p.truck_mph + self.p.stop_h
            if hrs > self.p.max_truck_h:
                continue
            u, c, m = self.trucks(np.maximum(self.out[a] + self.out[b], self.inn[a] + self.inn[b]), 2 * one_way)
            if best is None or u < best.usd_day:
                best = Option("truck2", tuple(sorted((g, h))), (a, b), u, c, 0.0, m, hrs)
        return best

    def feeder(self, anchor, feeders):
        R, tot, hmax = self.net.road_mi, [0.0, 0.0, 0.0], 0.0
        for f in feeders:
            h = R[f + 1, anchor + 1] / self.p.truck_mph
            if h > self.p.feeder_h or max(self.out[f].max(), self.inn[f].max()) > self.p.feeder_t:
                return None
            t = self.trucks(np.maximum(self.out[f], self.inn[f]), 2 * R[f + 1, anchor + 1])
            tot = [x + y for x, y in zip(tot, t)]; hmax = max(hmax, h)
        idx = [anchor, *feeders]
        load = np.maximum(self.out[idx].sum(0), self.inn[idx].sum(0))
        o = self._air("feeder", tuple(sorted(idx)), (anchor, tuple(feeders)), load, 2 * self.block(0, anchor + 1), tot)
        return Option(o.kind, o.gates, o.detail, o.usd_day, o.co2_t_day, o.block_h_day, o.truck_mi_day, hmax)


def options(net, p, allow_trucks=True, fuel_only=False, neighbours=12):
    """All useful options. An option that costs no less than its gateways served one by one is left out."""
    c, n = Costs(net, p, fuel_only), len(net.gates)
    single = []
    for g in range(n):
        s = [c.direct_air(g)] + ([c.truck_direct(g)] if allow_trucks else [])
        single.append(min((o for o in s if o), key=lambda o: o.usd_day))
    best = {(g,): single[g] for g in range(n)}
    alone = [o.usd_day for o in single]

    def add(o):
        if o and o.usd_day < sum(alone[g] for g in o.gates) - EPS and (o.gates not in best or o.usd_day < best[o.gates].usd_day):
            best[o.gates] = o
    near = [sorted((h for h in range(n) if h != g), key=lambda h: net.air_mi[g + 1, h + 1])[:neighbours] for g in range(n)]
    for g, h in sorted({tuple(sorted((g, h))) for g in range(n) for h in near[g]}):
        add(c.two_stop_air(g, h))
        if allow_trucks:
            add(c.truck_two(g, h)); add(c.feeder(g, (h,))); add(c.feeder(h, (g,)))
    if allow_trucks:
        for a in range(n):
            ok = [f for f in near[a] if net.road_mi[f + 1, a + 1] / p.truck_mph <= p.feeder_h]
            for f in itertools.combinations(ok, 2):
                add(c.feeder(a, f))
    return list(best.values())


def solve_milp(opts, n, solver="HIGHS", seconds=300):
    import pulp
    m = pulp.LpProblem("network", pulp.LpMinimize)
    x = [pulp.LpVariable(f"x{i}", cat="Binary") for i in range(len(opts))]
    m += pulp.lpSum(o.usd_day * v for o, v in zip(opts, x))
    cover = [[] for _ in range(n)]
    for o, v in zip(opts, x):
        for g in o.gates:
            cover[g].append(v)
    for g in range(n):
        m += pulp.lpSum(cover[g]) == 1
    s = {"HIGHS": lambda: pulp.HiGHS(msg=False, timeLimit=seconds), "CBC": lambda: pulp.PULP_CBC_CMD(msg=False, timeLimit=seconds),
         "GUROBI": lambda: pulp.GUROBI(msg=False, timeLimit=seconds)}[solver]()
    t = time.perf_counter(); m.solve(s); dt = time.perf_counter() - t
    if pulp.LpStatus[m.status] != "Optimal":
        raise RuntimeError(pulp.LpStatus[m.status])
    return [o for o, v in zip(opts, x) if v.value() > 0.5], dt


def anneal(opts, n, seed=0, iters=60000, t0=0.05, t1=1e-4):
    """Metaheuristic (simulated annealing): force a random option into the plan, repair the gateways it displaces."""
    rng = np.random.default_rng(seed)
    single = {o.gates[0]: o for o in opts if len(o.gates) == 1}
    multi = [o for o in opts if len(o.gates) > 1]
    plan = [single[g] for g in range(n)]             # plan[g] = option that serves gateway g
    cost = best_cost = sum(o.usd_day for o in plan); best = list(plan)
    if not multi:
        return sorted(set(plan), key=lambda o: o.gates), 0.0
    gain = np.array([sum(single[g].usd_day for g in o.gates) - o.usd_day for o in multi]); pr = gain / gain.sum()
    pick, u = rng.choice(len(multi), size=iters, p=pr), rng.random(iters)
    by_gate = [[o for o in multi if g in o.gates] for g in range(n)]
    t = time.perf_counter()
    for k in range(iters):
        new = multi[pick[k]]
        if plan[new.gates[0]] is new:
            delta, change = single_cost(single, new.gates) - new.usd_day, {g: single[g] for g in new.gates}
        else:
            old = {id(plan[g]): plan[g] for g in new.gates}
            free = {g for o in old.values() for g in o.gates} - set(new.gates)
            change = {g: new for g in new.gates}
            add = new.usd_day
            while free:  # repair: best option that fits entirely in the freed gateways
                g = min(free)
                c = min([single[g]] + [o for o in by_gate[g] if free.issuperset(o.gates)],
                        key=lambda o: o.usd_day - sum(single[q].usd_day for q in o.gates))
                add += c.usd_day; free -= set(c.gates); change.update({q: c for q in c.gates})
            delta = add - sum(o.usd_day for o in old.values())
        temp = best_cost * t0 / n * (t1 / t0) ** (k / iters)
        if delta < 0 or u[k] < math.exp(-delta / temp):
            for g, o in change.items():
                plan[g] = o
            cost += delta
            if cost < best_cost - 1e-6:
                best_cost, best = cost, list(plan)
    return sorted({id(o): o for o in best}.values(), key=lambda o: o.gates), time.perf_counter() - t


def swarm(opts, n, seed=0, particles=40, iters=150, inertia=0.72, own=1.5, group=1.5):
    """Swarm intelligence (particle swarm, random keys): a particle gives every shared option a priority.
    Options enter the plan from high to low priority while their gateways are free and the priority is above zero."""
    rng = np.random.default_rng(seed)
    single = {o.gates[0]: o for o in opts if len(o.gates) == 1}
    multi = [o for o in opts if len(o.gates) > 1]
    if not multi:
        return [single[g] for g in range(n)], 0.0
    gain = np.array([single_cost(single, o.gates) - o.usd_day for o in multi])
    mask = [sum(1 << g for g in o.gates) for o in multi]

    def decode(x):
        used, saved, taken = 0, 0.0, []
        for i in np.argsort(-x):
            if x[i] <= 0:
                break
            if not used & mask[i]:
                used |= mask[i]; saved += gain[i]; taken.append(i)
        return saved, taken
    t = time.perf_counter()
    x = rng.uniform(-0.2, 1, (particles, len(multi))) * rng.uniform(0, 1, (particles, 1)) + gain / gain.max()
    v = rng.uniform(-0.1, 0.1, x.shape)
    score = np.array([decode(p)[0] for p in x]); px, ps = x.copy(), score.copy()
    for _ in range(iters):
        lead = px[ps.argmax()]
        v = inertia * v + own * rng.random(x.shape) * (px - x) + group * rng.random(x.shape) * (lead - x)
        v = np.clip(v, -0.5, 0.5); x = np.clip(x + v, -1, 2)
        score = np.array([decode(p)[0] for p in x])
        up = score > ps; px[up], ps[up] = x[up], score[up]
    plan = [multi[i] for i in decode(px[ps.argmax()])[1]]
    free = set(range(n)) - {g for o in plan for g in o.gates}
    return sorted(plan + [single[g] for g in free], key=lambda o: o.gates), time.perf_counter() - t


def single_cost(single, gates):
    return sum(single[g].usd_day for g in gates)


def totals(plan):
    return dict(usd_day=sum(o.usd_day for o in plan), co2_t_day=sum(o.co2_t_day for o in plan),
                block_h_day=sum(o.block_h_day for o in plan), truck_mi_day=sum(o.truck_mi_day for o in plan))
