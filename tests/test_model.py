import itertools
from dataclasses import replace
from types import SimpleNamespace
import numpy as np, pytest
from air_to_truck import inputs as I, model as M, ask

P = I.Params()


def toy(seed=0, n=6):
    r = np.random.default_rng(seed)
    pt = np.vstack([[0, 0], r.uniform(-600, 600, (n, 2))])
    air = np.linalg.norm(pt[:, None] - pt[None], axis=2)
    return I.Network("HUB", [f"G{i}" for i in range(n)], [1, 2], r.uniform(2, 18, (n, 2)), r.uniform(2, 18, (n, 2)), air, air * 1.2, 0.63, 0.0019)


def brute(opts, n):
    best = [np.inf]
    def go(left, cost):
        if cost >= best[0]:
            return
        if not left:
            best[0] = cost; return
        g = min(left)
        for o in opts:
            if g in o.gates and left.issuperset(o.gates):
                go(left - set(o.gates), cost + o.usd_day)
    go(frozenset(range(n)), 0.0)
    return best[0]


@pytest.mark.parametrize("seed", range(6))
def test_milp_annealing_and_swarm_match_brute_force(seed):
    net = toy(seed); o = M.options(net, P)
    ref = brute(o, 6)
    assert M.totals(M.solve_milp(o, 6)[0])["usd_day"] == pytest.approx(ref)
    assert M.totals(M.anneal(o, 6, iters=8000)[0])["usd_day"] == pytest.approx(ref)
    assert M.totals(M.swarm(o, 6)[0])["usd_day"] == pytest.approx(ref)


def test_every_gateway_served_exactly_once():
    net = toy(3); o = M.options(net, P)
    for plan in (M.solve_milp(o, 6)[0], M.anneal(o, 6, iters=3000)[0], M.swarm(o, 6, iters=40)[0]):
        assert sorted(g for x in plan for g in x.gates) == list(range(6))


def test_trucks_never_make_the_plan_worse_and_respect_the_hour_limit():
    for s in range(5):
        net = toy(s)
        a = M.totals(M.solve_milp(M.options(net, P, False), 6)[0])["usd_day"]
        plan = M.solve_milp(M.options(net, P, True), 6)[0]
        assert M.totals(plan)["usd_day"] <= a + 1e-6
        assert all(o.truck_h <= P.max_truck_h for o in plan)


def test_fleet_carries_the_load_at_lowest_cost():
    c = M.Costs(toy(), P); (u1, _, k1), (u2, _, k2) = c.types
    for load in (0.5, 15, 15.1, 42, 60, 97):
        ref = min(a * u1 + b * u2 for a, b in itertools.product(range(9), range(5)) if a * k1 + b * k2 >= load and a + b)
        assert c.fleet(load, 1.0)[0] == pytest.approx(ref)


def test_large_gateways_keep_their_plane():
    net = toy(1); net.out_t[2] = 80
    assert not any(o.kind == "feeder" and 2 in o.detail[1] for o in M.options(net, P))


def test_question_reader_and_limits():
    assert ask.read_rules("What if trucks may drive 10 hours and volume drops 10%?") == {"max_truck_h": 10.0, "volume_change_pct": -10.0}
    with pytest.raises(ValueError):
        ask.check({"max_truck_h": 20})
    with pytest.raises(ValueError):
        ask.check({"delete_everything": 1})


def test_claude_path_uses_the_tool_answer_and_the_optimizer():
    seen = {}
    def create(**k):
        seen.update(k); return SimpleNamespace(content=[SimpleNamespace(type="tool_use", input={"max_truck_h": 11})])
    r = ask.answer("let one driver do a full legal day", toy(), SimpleNamespace(messages=SimpleNamespace(create=create)))
    assert seen["tool_choice"]["name"] == "run_scenario" and r["settings"] == {"max_truck_h": 11} and r["saving_usd_day"] >= 0
