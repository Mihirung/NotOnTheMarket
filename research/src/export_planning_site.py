"""The site's "Move or improve?" figures: research/outputs/site5/planning.json.

Council-level only. For each home-improvement job: the share of decided applications approved (all covered
councils, and each council with enough of them), the extra price growth against neighbouring homes and the
change in the chance of a sale in the three years after approval (both from planning_tests.json). A postcode
sector is named with its council where nine in ten of its applications are lodged there, so the owner's page
can open on the right council. Rerun it as the download adds councils (README). Nothing about a single home or application leaves this script.

    python research/src/export_planning_site.py [out_dir]
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import planning_signals as PS  # noqa: E402

APPS = Path("research/data/planning/applications.parquet")
TESTS = Path("research/outputs/planning/planning_tests.json")
JOBS = {"two_storey": "Two-storey extension", "loft": "Loft conversion", "extension": "Single-storey extension",
        "side": "Side extension", "rear": "Rear extension", "basement": "Basement", "outbuilding": "Garden building",
        "front": "Porch or bay", "garage": "Garage"}
MIN_JOB, MIN_SECTOR, SECTOR_SHARE = 50, 20, 0.9
# A council whose 2003-2019 record holds fewer home-improvement decisions than this is left out: for a new
# unitary council (Somerset, North Yorkshire) PlanIt keeps those years under the old districts, so the
# council's own area holds only county matters.
MIN_COUNCIL = 1000
NAME = {"BCP": "Bournemouth, Christchurch and Poole", "Bath": "Bath and North East Somerset",
        "Blackburn": "Blackburn with Darwen", "Bracknell": "Bracknell Forest", "Brighton": "Brighton and Hove",
        "Chester": "Cheshire West and Chester", "Durham": "County Durham", "East Riding": "East Riding of Yorkshire",
        "Hull": "Kingston upon Hull", "North East Lincs": "North East Lincolnshire", "North Lincs": "North Lincolnshire",
        "Northumberland (County)": "Northumberland", "Richmond": "Richmond upon Thames", "Scilly Isles": "Isles of Scilly",
        "Southend": "Southend-on-Sea", "Stoke on Trent": "Stoke-on-Trent", "Telford": "Telford and Wrekin",
        "Windsor": "Windsor and Maidenhead"}


def main(out_dir="research/outputs/site5"):
    R = json.load(open(TESTS))
    a = pd.read_parquet(APPS, columns=["area_name", "state", "job", "start", "postcode"])
    a = a[~a.area_name.isin(PS.incomplete_councils())]
    a["area_name"] = a.area_name.astype(str).map(lambda n: NAME.get(n, n))
    years = (int(a.start.dt.year.min()), int(a.start.dt.year.max()))

    # sector -> council, where the sector's applications are nearly all lodged with one council
    pc = a.postcode.fillna("").astype(str).str.upper().str.strip()
    ok = pc.str.len() >= 5
    sec = pc[ok].str[:-2].str.strip()
    s = pd.DataFrame({"sector": sec, "council": a.area_name[ok]}).groupby(["sector", "council"]).size()
    tot = s.groupby(level=0).sum()
    top = s.groupby(level=0).idxmax().map(lambda t: t[1])
    share = s.groupby(level=0).max() / tot
    sectors = {k: top[k] for k in tot.index if tot[k] >= MIN_SECTOR and share[k] >= SECTOR_SHARE}

    d = a[a.state.isin(["approved", "refused"]) & a.job.isin(JOBS)].copy()
    d["y"] = (d.state == "approved").astype(float)
    g = d.groupby(["area_name", "job"]).y.agg(["mean", "size"])
    councils = {}
    for c, sub in d.groupby("area_name"):
        if len(sub) < MIN_COUNCIL:
            continue
        jobs = {j: [round(float(g.loc[(c, j), "mean"]), 3), int(g.loc[(c, j), "size"])]
                for j in JOBS if (c, j) in g.index and g.loc[(c, j), "size"] >= MIN_JOB}
        councils[c] = {"approved": round(float(sub.y.mean()), 3), "decided": int(len(sub)), "jobs": jobs}

    sectors = {k: v for k, v in sectors.items() if v in councils}
    jobs = {}
    for j, lab in JOBS.items():
        nat = d[d.job == j].y
        va, bj = R["value_added"][j], R["by_job"].get(f"job_{j}", {})
        jobs[j] = {"label": lab, "approved": round(float(nat.mean()), 3), "decided": int(len(nat)),
                   "extra_growth_pct": va["extra_growth_pct"], "range_pct": va["range_pct"],
                   "repeat_sales": va["repeat_sales"], "sale_after_approval": bj.get("times_base")}
    out = {"years": years, "councils_n": len(councils), "jobs": jobs, "councils": councils, "sectors": sectors,
           "approved_all": round(float(d.y.mean()), 3)}
    p = Path(out_dir) / "planning.json"
    p.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {p} ({p.stat().st_size / 1024:.0f} KB): {len(councils)} councils, {len(sectors)} sectors, "
          f"years {years[0]}-{years[1]}, {len(d):,} decided home-improvement applications")


if __name__ == "__main__":
    main(*sys.argv[1:])
