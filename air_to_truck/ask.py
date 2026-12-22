"""Ask the model in plain English.

    python -m air_to_truck.ask "What if trucks may drive 10 hours and volume drops 10%?"

Claude turns the question into model settings through a strict tool schema (with ANTHROPIC_API_KEY); without a key a small
rule-based reader does it. The optimizer, never the language model, produces the numbers.
"""
import os, re, sys
from dataclasses import replace
from . import inputs as I
from .run import compare, describe

LIMITS = {"max_truck_h": (2, 11), "volume_change_pct": (-60, 100), "truck_usd_mile": (1, 10), "jet_usd_gal": (1, 10), "truck_t": (4, 20)}
TOOL = {"name": "run_scenario", "description": "Re-optimize the hub network with changed settings. Only include settings the user mentions.",
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {
            "max_truck_h": {"type": "number", "description": "longest allowed road leg in hours (legal limit 11)"},
            "volume_change_pct": {"type": "number", "description": "change in freight volume, e.g. -10"},
            "truck_usd_mile": {"type": "number"}, "jet_usd_gal": {"type": "number"},
            "truck_t": {"type": "number", "description": "usable tonnes per truck"}}}}


def check(s):
    for k, v in s.items():
        if k not in LIMITS:
            raise ValueError(f"unknown setting {k}")
        lo, hi = LIMITS[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
            raise ValueError(f"{k} must be between {lo} and {hi}, got {v}")
    return s


def read_rules(q):
    q, s = q.lower(), {}
    if m := re.search(r"(\d+(?:\.\d+)?)\s*(?:-\s*)?(?:hours?|h)\b", q):
        s["max_truck_h"] = float(m[1])
    if m := re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", q):
        s["volume_change_pct"] = float(m[1]) * (-1 if re.search(r"drop|fall|fell|declin|less|lower|lose|down|decrease", q) else 1)
    if m := re.search(r"(?:jet fuel|kerosene|fuel)\D{0,30}\$?\s*(\d+(?:\.\d+)?)", q):
        s["jet_usd_gal"] = float(m[1])
    return s


def read_claude(q, client, model="claude-sonnet-5-6"):
    r = client.messages.create(model=model, max_tokens=300, tools=[TOOL], tool_choice={"type": "tool", "name": "run_scenario"},
                               messages=[{"role": "user", "content": q}])
    return next(b.input for b in r.content if b.type == "tool_use")


def answer(q, net, client=None):
    s = check(read_claude(q, client) if client else read_rules(q))
    if not s:
        raise ValueError("no setting found: mention truck hours, volume, fuel price or truck cost")
    f = 1 + s.get("volume_change_pct", 0) / 100
    n2 = replace(net, out_t=net.out_t * f, in_t=net.in_t * f)
    p = replace(I.Params(), **{k: float(v) for k, v in s.items() if k != "volume_change_pct"})
    _, plan, c = compare(n2, p)
    road = [d["stops"] for d in describe(n2, plan) if d["kind"].startswith("truck")]
    return dict(settings=s, trucked=road, saving_usd_day=round(c["save_usd"]), saving_pct=round(100 * c["save_pct"], 1), co2_saved_t_day=round(c["co2_save_t"], 1),
                text=f"With {', '.join(f'{k} = {v:g}' for k, v in s.items())}: truck {', '.join(road) or 'no lane'}. "
                     f"Saves ${c['save_usd']:,.0f} a day ({100 * c['save_pct']:.1f}%) and {c['co2_save_t']:.0f} t of CO2 against the best all-plane plan.")


if __name__ == "__main__":
    from .run import load
    cl = None
    if os.environ.get("ANTHROPIC_API_KEY"):
        import anthropic; cl = anthropic.Anthropic()
    print(answer(" ".join(sys.argv[1:]), load()[0]["CVG"], cl)["text"])
