"""Real inputs: 2025 cargo flights (BTS T-100), aircraft cost and fuel (BTS Form 41 P-5.2), road distances (Natural Earth roads)."""
import json, math
from dataclasses import dataclass, field
import networkx as nx, numpy as np, pandas as pd
from scipy.spatial import cKDTree

LB_PER_T = 2204.62
KM_PER_MI = 1.609344


@dataclass(frozen=True)
class Params:
    truck_usd_mile: float = 2.336     # ATRI, average operating cost per mile in 2025
    truck_mpg: float = 6.5            # typical long-haul truck
    diesel_kg_gal: float = 10.19      # EPA emission factor, kg CO2 per gallon
    jet_kg_gal: float = 9.75          # EPA emission factor, kg CO2 per gallon
    jet_usd_gal: float = 2.25         # FedEx average 2025, BTS Form 41 P-12A
    truck_t: float = 10.0             # express freight fills a 53 ft trailer by volume long before its weight limit
    truck_mph: float = 52.0           # door to door average, including stops
    max_truck_h: float = 8.0          # longest road leg we allow; 11 h is the US legal limit for one driver
    feeder_h: float = 3.0             # longest truck leg from a small gateway to a neighbour that keeps its plane
    feeder_t: float = 20.0            # only gateways up to this many peak tonnes a day may lose their plane to a neighbour
    peak: float = 1.2                 # daily peak over the monthly average
    stop_h: float = 0.75              # ground time cost of an extra stop, in block hours
    # non-fuel cost per block hour and fuel burn, from Form 41 (737: Sun Country, the lowest reported, so trucks are not flattered)
    air: tuple = (("737", 2830.0, 895.0, 15.0), ("767", 5340.0, 1706.0, 42.0))  # name, usd/h, gal/h, usable tonnes


def load_t100(path):
    d = pd.read_csv(path)
    return d[(d.AIRCRAFT_CONFIG == 2) & (d.DEPARTURES_PERFORMED > 0) & (d.ORIGIN != d.DEST)]


def block_time_model(t100):
    """Ramp-to-ramp hours = a + b * miles, least squares on clean cargo jet rows (some airlines misreport times)."""
    x = t100[(t100.DISTANCE.between(150, 2600)) & t100.AIRCRAFT_TYPE.between(600, 699) & (t100.RAMP_TO_RAMP > 0)].copy()
    x["h"] = x.RAMP_TO_RAMP / x.DEPARTURES_PERFORMED / 60
    x = x[(x.DISTANCE / x.h).between(120, 560)]
    b, a = np.polyfit(x.DISTANCE, x.h, 1, w=np.sqrt(x.DEPARTURES_PERFORMED))
    return float(a), float(b)


class Roads:
    """Shortest path on real roads; short straight links join the gaps between the source's road segments."""

    def __init__(self, geojson, snap_km=6.0, detour=1.0):
        g, pts = nx.Graph(), []
        for f in json.load(open(geojson))["features"]:
            p = f["properties"]
            if p.get("continent") != "North America" or "Ferry" in str(p.get("type")) or not f["geometry"]:
                continue
            ge = f["geometry"]
            for line in ([ge["coordinates"]] if ge["type"] == "LineString" else ge["coordinates"]):
                q = [(round(x, 4), round(y, 4)) for x, y, *_ in line]
                for u, v in zip(q, q[1:]):
                    if u != v:
                        g.add_edge(u, v, km=gc_km(u, v))
        self.g, self.nodes = g, list(g.nodes)
        self.xy = np.array([_xyz(n) for n in self.nodes])
        self.tree = cKDTree(self.xy)
        ends = [i for i, n in enumerate(self.nodes) if g.degree(n) == 1]
        for i, near in zip(ends, self.tree.query_ball_point(self.xy[ends], snap_km)):
            for j in sorted(near, key=lambda j: gc_km(self.nodes[i], self.nodes[j]))[:4]:
                if i != j and not g.has_edge(self.nodes[i], self.nodes[j]):
                    g.add_edge(self.nodes[i], self.nodes[j], km=gc_km(self.nodes[i], self.nodes[j]))

    def miles_from(self, origin, targets):
        """origin, targets: (lon, lat). Miles by road, including the straight link to the nearest road."""
        _, o = self.tree.query(_xyz(origin))
        dist = nx.single_source_dijkstra_path_length(self.g, self.nodes[o], weight="km")
        out = {}
        for k, t in targets.items():
            _, n = self.tree.query(_xyz(t))
            n = self.nodes[n]
            out[k] = (dist[n] + gc_km(origin, self.nodes[o]) + gc_km(t, n)) / KM_PER_MI if n in dist else math.inf
        return out


def gc_km(a, b):
    la1, la2 = math.radians(a[1]), math.radians(b[1])
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin(math.radians(b[0] - a[0]) / 2) ** 2
    return 12742 * math.asin(math.sqrt(min(1, h)))


def _xyz(p):
    lo, la = math.radians(p[0]), math.radians(p[1])
    return 6371 * math.cos(la) * math.cos(lo), 6371 * math.cos(la) * math.sin(lo), 6371 * math.sin(la)


@dataclass
class Network:
    hub: str
    gates: list                # gateway airports
    months: list
    out_t: np.ndarray          # tonnes per operating day, hub to gateway [gate, month]
    in_t: np.ndarray           # tonnes per operating day, gateway to hub
    air_mi: np.ndarray         # great-circle miles between all points, index 0 is the hub
    road_mi: np.ndarray        # road miles between all points, index 0 is the hub
    a: float                   # block time model
    b: float
    flown: pd.DataFrame = field(default=None)  # what was flown, for the baseline


def build_network(t100, airports, roads, hub, carriers, months, min_flights=75, days=21.0, max_mi=2600, countries=("US",)):
    t = t100[t100.UNIQUE_CARRIER.isin(carriers) & t100.MONTH.isin(months) & t100.DISTANCE.le(max_mi)]
    t = t[t.ORIGIN_COUNTRY.isin(countries) & t.DEST_COUNTRY.isin(countries)]
    o, i = t[t.ORIGIN == hub], t[t.DEST == hub]
    dep = o.groupby("DEST").DEPARTURES_PERFORMED.sum().add(i.groupby("ORIGIN").DEPARTURES_PERFORMED.sum(), fill_value=0)
    lonlat = {r.iata_code: (r.longitude_deg, r.latitude_deg) for r in airports.itertuples()}
    gates = sorted(g for g in dep[dep >= 2 * min_flights].index if g in lonlat)
    base = roads.miles_from(lonlat[hub], {g: lonlat[g] for g in gates})
    gates = [g for g in gates if np.isfinite(base[g])]  # islands have no road
    pv = lambda d, k: d.pivot_table(index=k, columns="MONTH", values="FREIGHT", aggfunc="sum", fill_value=0).reindex(index=gates, columns=months, fill_value=0).to_numpy() / LB_PER_T / days
    pts = [hub] + gates
    air = np.array([[gc_km(lonlat[p], lonlat[q]) / KM_PER_MI for q in pts] for p in pts])
    road = np.array([[m[q] for q in pts] for m in (roads.miles_from(lonlat[p], {q: lonlat[q] for q in pts}) for p in pts)])
    a, b = block_time_model(t100)
    fl = pd.concat([o.assign(gate=o.DEST, way="out"), i.assign(gate=i.ORIGIN, way="in")])
    fl = fl[fl.gate.isin(gates)].groupby(["gate", "way", "AIRCRAFT_TYPE"], as_index=False).agg(
        flights=("DEPARTURES_PERFORMED", "sum"), tonnes=("FREIGHT", lambda v: v.sum() / LB_PER_T), payload=("PAYLOAD", lambda v: v.sum() / LB_PER_T))
    return Network(hub, gates, list(months), pv(o, "DEST"), pv(i, "ORIGIN"), air, road, a, b, fl)
