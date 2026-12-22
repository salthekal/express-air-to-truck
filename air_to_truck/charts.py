"""Charts from outputs/results.json: map of the plan, and what each extra truck hour is worth."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

INK, MUTE, ROAD, PLANE, TRUCK = "#17202e", "#64748b", "#e3e8ef", "#94a3b8", "#c2410c"


def main():
    r = json.load(open("outputs/results.json")); ap = pd.read_csv("data/airports.csv").dropna(subset=["iata_code"]).set_index("iata_code")
    xy = lambda c: (ap.longitude_deg[c], ap.latitude_deg[c])
    fig, ax = plt.subplots(figsize=(10, 6))
    for f in json.load(open("data/ne_10m_roads.geojson"))["features"]:
        g, q = f["geometry"], f["properties"]
        if g and q.get("continent") == "North America" and q.get("scalerank", 9) <= 7:
            for ln in ([g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]):
                ax.plot(*zip(*[(p[0], p[1]) for p in ln]), color=ROAD, lw=.6, zorder=1)
    hub = xy("CVG"); trucked = set()
    line = lambda a, b, c, w, z: ax.plot([a[0], b[0]], [a[1], b[1]], color=c, lw=w, zorder=z)
    for o in r["plan_mix"]:
        s = o["stops"].split()
        if o["kind"].startswith("truck"):
            pts = [hub] + [xy(x) for x in s]; trucked |= set(s)
            for a, b in zip(pts, pts[1:]): line(a, b, TRUCK, 2.6, 4)
        elif o["kind"] == "feeder":
            an = s[-1]; line(hub, xy(an), PLANE, 1.3, 2)
            for x in s[:-2]: line(xy(x), xy(an), TRUCK, 2.6, 4); trucked.add(x)
        else:
            pts = [hub] + [xy(x) for x in s] + [hub]
            for a, b in zip(pts, pts[1:]): line(a, b, PLANE, 1.3, 2)
    off = {"MKE": (-6, 7, "right"), "ORD": (-7, -4, "right"), "PHL": (6, -11, "left"), "BWI": (4, -12, "left"), "JFK": (7, -2, "left"), "ONT": (7, -10, "left")}
    for g in r["network"]["gateways"]:
        x, y = xy(g); on = g in trucked
        ax.scatter(x, y, s=34, color=TRUCK if on else PLANE, zorder=5, edgecolor="white", lw=1)
        dx, dy, ha = off.get(g, (6, 5, "left"))
        ax.annotate(g, (x, y), (dx, dy), textcoords="offset points", ha=ha, fontsize=9.5, color=INK, weight="bold" if on else "normal", zorder=6)
    ax.scatter(*hub, s=120, marker="s", color=INK, zorder=7); ax.annotate("Cincinnati hub", hub, (0, -17), textcoords="offset points", ha="center", fontsize=10.5, weight="bold", color=INK, zorder=8)
    ax.set_xlim(-126, -66); ax.set_ylim(24, 50); ax.set_aspect(1.28); ax.axis("off")
    ax.plot([], [], color=TRUCK, lw=2.6, label="moves to truck"); ax.plot([], [], color=PLANE, lw=1.3, label="stays on a plane")
    ax.legend(loc="lower left", frameon=False, fontsize=10.5)
    ax.set_title("Best plan with trucks allowed up to 8 hours", loc="left", fontsize=14, weight="bold", color=INK)
    fig.tight_layout(); fig.savefig("outputs/plan_map.png", dpi=150); plt.close(fig)

    h = pd.DataFrame(r["by_hours"]); prev, lab = set(), []
    for t in h.trucked:
        lab.append(", ".join(x for x in t if x not in prev)); prev |= set(t)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    b = ax.bar(h.max_truck_h, h.save_usd / 1000, color=[TRUCK if x == 8 else PLANE for x in h.max_truck_h], width=.7)
    for x, v, l in zip(h.max_truck_h, h.save_usd / 1000, lab):
        ax.text(x, v + 2, f"${v:.0f}k" + (f"\n+ {l.replace(', ', chr(10) + '+ ')}" if l else ""), ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.set_ylim(0, 185); ax.set_yticks([]); ax.set_xticks(h.max_truck_h); ax.set_xlabel("Longest truck leg allowed (hours)", color=MUTE)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.set_title("What each extra truck hour is worth: saving per day, and the lanes it unlocks", loc="left", fontsize=13, weight="bold", color=INK)
    fig.tight_layout(); fig.savefig("outputs/hours.png", dpi=150)


if __name__ == "__main__":
    main()
