"""Write research/outputs/planning/PLANNING.md from planning_tests.json (planning_analysis.py) and
research/outputs/signals/SCREEN_PLANNING.json (screen_planning.py).

    python planning_report.py
"""
import json
from pathlib import Path

OUT = Path("research/outputs/planning")
NICE = {"two_storey": "Two-storey extension", "loft": "Loft conversion", "extension": "Extension (unspecified)",
        "side": "Side extension", "rear": "Rear extension", "basement": "Basement", "outbuilding": "Outbuilding",
        "front": "Front (porch, bay)", "windows": "Windows and doors", "boundary": "Fences, walls, gates",
        "garage": "Garage", "new_home": "New home on the plot", "split": "Conversion to flats",
        "demolition": "Demolition", "lawful": "Lawful development certificate", "listed": "Listed building consent",
        "trees": "Trees", "alterations": "Alterations", "change_of_use": "Change of use", "commercial": "Commercial",
        "wraparound": "Wraparound extension", "other": "Other"}


def x(v):
    return f"{v['times_base']:.2f}x" if v.get("times_base") is not None else ""


def main():
    R = json.load(open(OUT / "planning_tests.json"))
    S = json.load(open("research/outputs/signals/SCREEN_PLANNING.json"))
    sa = S["bands"]["all"]["gain"]["with all"]
    t = R["timing"]; ev = R["by_year"]["approved"]; ap = R["approval"]; va = R["value_added"]
    md = ["# Planning applications: what they tell us", "",
          f"{R['applications']:,} applications in {R['council_areas']} council areas fetched in full (2003 to 2019), "
          f"{100 * R['linked_share']:.0f}% joined to a home with a sale record. Sale chances are like for like (kind of",
          "home, years owned, price band, year); ranges are 95%.", "",
          "## Ranking: not used", "",
          f"On homes not yet listed (screen_planning.py), the planning columns add {sa[0]:+.3f} lift "
          f"({sa[1]:+.3f} to {sa[2]:+.3f}). On all sellers over 2015 to 2019 a small model on top of the national",
          f"score loses {R['on_top_of_model']['gain']:+.3f} ({R['on_top_of_model']['gain_range'][0]:+.3f} to "
          f"{R['on_top_of_model']['gain_range'][1]:+.3f}). The model already reads most of what planning says.", "",
          "## When owners sell", "",
          "| After the latest application | Home-years | Chance of a sale |", "|---|---|---|"]
    for k, lab in (("approved_1y", "approved last year"), ("approved_2_3y", "approved two or three years ago"),
                   ("pending", "still undecided"), ("refused_1y", "refused last year"),
                   ("withdrawn_1y", "withdrawn last year"), ("applied_1y", "any application last year")):
        md.append(f"| {lab} | {t[k]['rows']:,} | {x(t[k])} |")
    md += ["", "Years from the first approval (0 is the year it was lodged): "
           + ", ".join(f"{k}: {v['times_base']:.2f}x" for k, v in ev.items()) + ".",
           "The peak around year 0 is new owners applying soon after buying, not a forecast. After approval owners",
           "stay: the chance of a sale is about 20% lower for three years, then recovers.", "",
           "## By job (three years after approval) and what it adds", "",
           "| Job | Chance of a sale | Approved | Extra price growth against neighbours | Repeat sales | Typical first price |",
           "|---|---|---|---|---|---|"]
    jobs = sorted([k for k in va if not k.startswith("_")], key=lambda k: -va[k]["extra_growth_pct"])
    for j in jobs:
        bj = R["by_job"].get(f"job_{j}", {}); aj = ap["by_job"].get(j, {})
        v = va[j]
        md.append(f"| {NICE.get(j, j)} | {x(bj) if bj else ''} | {100 * aj['approved']:.0f}% of {aj['decided']:,} | "
                  f"{v['extra_growth_pct']:+.1f}% ({v['range_pct'][0]:.1f} to {v['range_pct'][1]:.1f}) | "
                  f"{v['repeat_sales']:,} | £{v['typical_first_price']:,.0f} |")
    ba = sorted(ap["by_area"].items(), key=lambda kv: kv[1])
    md += ["", "Extra growth is the sale price after the job against the same years' growth at neighbouring homes",
           "with no application; it is before building costs.", "",
           f"## Approval: {100 * ap['approved_share']:.1f}% of {ap['decided']:,} decided applications", "",
           f"A model of the job, where the home stands, its type and garden, the council and the year predicts "
           f"approval with AUC {ap['cv_auc']:.2f}.",
           "By council the share approved runs from " + ", ".join(f"{a} {100 * v:.0f}%" for a, v in ba[:3])
           + " to " + ", ".join(f"{a} {100 * v:.0f}%" for a, v in ba[-3:])
           + " (councils record outcomes differently, so the top of the range is partly bookkeeping).", ""]
    (OUT / "PLANNING.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
