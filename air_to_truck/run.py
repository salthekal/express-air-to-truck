"""Full analysis: DHL-partner network at Cincinnati, sensitivity, and a scale test on the UPS and FedEx hubs.

    python -m air_to_truck.run
"""
import json, os
from dataclasses import replace
import numpy as np, pandas as pd
from . import inputs as I, model as M

MONTHS, DAYS_YEAR = range(1, 10), 252   # January to September 2025; 21 working days a month
TYPE = {617: "737", 619: "737", 625: "767", 626: "767"}


def load():
    t = I.load_t100("data/T_T100_SEGMENT_ALL_CARRIER.csv")
    ap = pd.read_csv("data/airports.csv"); ap = ap[ap.iata_code.notna()]
    r = I.Roads("data/ne_10m_roads.geojson")
    return dict(CVG=I.build_network(t, ap, r, "CVG", ["ABX", "KLQ"], MONTHS),
                SDF=I.build_network(t, ap, r, "SDF", ["5X"], MONTHS, min_flights=50),
                MEM=I.build_network(t, ap, r, "MEM", ["FX"], MONTHS, min_flights=50)), t


def flown_cost(t, net, p):
    """What was really flown between the hub and these gateways (and between gateways), priced with the same cost model."""
    pts = [net.hub] + net.gates
    x = t[t.UNIQUE_CARRIER.isin(["ABX", "KLQ"]) & t.MONTH.isin(MONTHS) & t.ORIGIN.isin(pts) & t.DEST.isin(pts)]
    x = x[x.AIRCRAFT_TYPE.isin(TYPE)]
    rate = {k: (u + g * p.jet_usd_gal, g * p.jet_kg_gal / 1000) for k, u, g, _ in p.air}
    h = x.DEPARTURES_PERFORMED * (net.a + net.b * x.DISTANCE)
    k = x.AIRCRAFT_TYPE.map(TYPE)
    d = 21 * len(MONTHS)
    return dict(usd_day=float((h * k.map(lambda v: rate[v][0])).sum() / d), co2_t_day=float((h * k.map(lambda v: rate[v][1])).sum() / d),
                block_h_day=float(h.sum() / d), flights=int(x.DEPARTURES_PERFORMED.sum()), load_factor=float(x.FREIGHT.sum() / x.PAYLOAD.sum()))


def compare(net, p, **kw):
    n = len(net.gates)
    air, _ = M.solve_milp(M.options(net, p, False, **kw), n)
    mix, _ = M.solve_milp(M.options(net, p, True, **kw), n)
    a, b = M.totals(air), M.totals(mix)
    return air, mix, dict(air_usd=a["usd_day"], mix_usd=b["usd_day"], save_usd=a["usd_day"] - b["usd_day"], save_pct=1 - b["usd_day"] / a["usd_day"],
                          co2_save_t=a["co2_t_day"] - b["co2_t_day"], co2_pct=1 - b["co2_t_day"] / a["co2_t_day"],
                          block_h_saved=a["block_h_day"] - b["block_h_day"], truck_mi=b["truck_mi_day"])


def describe(net, plan):
    g = net.gates
    rows = []
    for o in plan:
        nm = [g[i] for i in o.detail] if o.kind != "feeder" else [g[i] for i in o.detail[1]] + ["via " + g[o.detail[0]]]
        rows.append(dict(kind=o.kind, stops=" ".join(nm), usd_day=round(o.usd_day), truck_h=round(o.truck_h, 1), co2_t_day=round(o.co2_t_day, 1)))
    return rows


def lanes(net, p):
    """Single lanes, plane against truck, for every gateway within one driver's legal day."""
    c = M.Costs(net, replace(p, max_truck_h=11.0)); f = M.Costs(net, replace(p, max_truck_h=11.0), fuel_only=True); out = []
    for i, g in enumerate(net.gates):
        a, t = c.direct_air(i), c.truck_direct(i)
        if t:
            out.append(dict(gate=g, road_miles=round(net.road_mi[0, i + 1]), truck_h=round(t.truck_h, 1), flight_h=round(c.block(0, i + 1), 1),
                            avg_t_day=round(float(np.maximum(net.out_t[i], net.in_t[i]).mean()), 1), trucks=round(t.truck_mi_day / 2 / net.road_mi[0, i + 1], 1),
                            air_usd=round(a.usd_day), air_fuel_usd=round(f.direct_air(i).usd_day), truck_usd=round(t.usd_day),
                            co2_air=round(a.co2_t_day, 1), co2_truck=round(t.co2_t_day, 1)))
    return sorted(out, key=lambda r: r["truck_h"])


def main():
    os.makedirs("outputs", exist_ok=True)
    nets, t = load(); net, p = nets["CVG"], I.Params(); n = len(net.gates)
    air, mix, base = compare(net, p)
    res = dict(network=dict(hub="CVG", airlines=["ABX Air", "Kalitta Charters II"], gateways=net.gates, months="Jan to Sep 2025",
                            block_time=dict(fixed_h=net.a, h_per_mile=net.b)),
               flown=flown_cost(t, net, p), base=base, plan_air=describe(net, air), plan_mix=describe(net, mix), lanes=lanes(net, p),
               by_hours=[dict(max_truck_h=h, **compare(net, replace(p, max_truck_h=float(h)))[2],
                              trucked=sorted(net.gates[g] for o in compare(net, replace(p, max_truck_h=float(h)))[1] if o.kind in ("truck", "truck2") for g in o.gates))
                         for h in range(4, 12)],
               fuel_only=compare(net, p, fuel_only=True)[2])
    sens = {}
    for name, kw in {"truck cost +50%": dict(truck_usd_mile=p.truck_usd_mile * 1.5), "8 t per truck": dict(truck_t=8.0), "12 t per truck": dict(truck_t=12.0),
                     "trucks 45 mph": dict(truck_mph=45.0), "peak 1.0": dict(peak=1.0), "peak 1.5": dict(peak=1.5),
                     "737 non-fuel cost doubled": dict(air=(("737", 5660.0, 895.0, 15.0), p.air[1])), "jet fuel $3.50": dict(jet_usd_gal=3.5)}.items():
        sens[name] = compare(net, replace(p, **kw))[2]
    res["sensitivity"] = sens
    scale = []
    for h, nt, kw, extra in [("CVG", net, {}, {}), ("SDF", nets["SDF"], {}, {}), ("MEM", nets["MEM"], {}, {}),
                             ("MEM, wide search", nets["MEM"], dict(max_truck_h=11.0, feeder_h=6.0, feeder_t=60.0), dict(neighbours=40))]:
        q = replace(p, **kw); G = len(nt.gates); o = M.options(nt, q, True, **extra)
        pl, tm = M.solve_milp(o, G); best = M.totals(pl)["usd_day"]
        cbc, tc = M.solve_milp(o, G, "CBC")
        g, ts = zip(*[(M.totals(a)["usd_day"] / best - 1, s) for a, s in (M.anneal(o, G, k) for k in range(5))])
        w, tw = zip(*[(M.totals(a)["usd_day"] / best - 1, s) for a, s in (M.swarm(o, G, k) for k in range(5))])
        scale.append(dict(network=h, gateways=G, options=len(o), milp_s=tm, cbc_s=tc, cbc_same=bool(np.isclose(M.totals(cbc)["usd_day"], best)),
                          sa_gap_mean=float(np.mean(g)), sa_gap_max=float(np.max(g)), sa_s=float(np.mean(ts)),
                          pso_gap_mean=float(np.mean(w)), pso_gap_max=float(np.max(w)), pso_s=float(np.mean(tw)), save_pct=None if extra else compare(nt, q)[2]["save_pct"]))
        print(scale[-1], flush=True)
    res["scale"] = scale
    json.dump(res, open("outputs/results.json", "w"), indent=1, default=float)
    return res


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: r[k] for k in ("flown", "base", "fuel_only")}, indent=1, default=float))
    for k in ("plan_air", "plan_mix", "lanes", "by_hours"):
        print(k); print(pd.DataFrame(r[k]).round(3).to_string())
    print(pd.DataFrame(r["sensitivity"]).T.round(3).to_string())
