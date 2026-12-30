"""Three checks on the survey changes: are they real, are they about the owner, and do they matter among the homes we would write to?

  1. Real: homes with an approved application decided between the two flights, against homes with no application on record.
  2. The owner: owners who were there through both flights and changed something, against other owners in the same 1 km square,
     year, tenth of the live model's figure and band of years owned; and by how much was built.
  3. The top tenth: sales against the live model's figure, set to each year's level, for every home and for the best tenth.

    python survey_change_checks.py <folder with years_held.parquet, c_*.parquet and pos/>

Writes research/outputs/signals/CHANGE_CHECKS.json and .md. Counts and rates only.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from micro_test import OUT, logit
from survey_change_test import SAY, flags

BOOT = 500


def load(F):
    H = pd.read_parquet(F / "years_held.parquet"); C = pd.concat([pd.read_parquet(p) for p in sorted(F.glob("c_*.parquet"))]); C = C[C.surveyed > .9].drop(columns="square").drop_duplicates("uprn")
    xy = pd.concat([pd.read_parquet(F / "pos" / f"{s}.parquet", columns=["uprn", "x", "y"]) for s in H.square.unique()]).drop_duplicates("uprn"); return H.merge(C, on="uprn").merge(xy, on="uprn").reset_index(drop=True)


def real(D):
    c = D.drop_duplicates("key"); a = pq.read_table("research/data/planning/applications.parquet", columns=["key", "job", "state", "decided"], filters=[("key", "in", c.key.tolist())]).to_pandas(); t = pd.to_datetime(a.decided, errors="coerce"); a["t"] = t.dt.year + t.dt.dayofyear / 365
    none = ~c.key.isin(a.key); a = a[a.state == "approved"].merge(c[["key", "day0", "day1"]], on="key"); a = a[(a.t > a.day0 - .3) & (a.t < a.day1 - 1)]; R = {}
    for nm, m in [(j, c.key.isin(a.key[a.job == j])) for j in ("rear", "two_storey", "side", "loft")] + [("no application", none)]:
        e, u = c.ext_m2[m] >= 6, c.up_m2[m] >= 6; R[nm] = [int(m.sum()), round(float(e.mean()), 3), round(float(u.mean()), 3), round(float((e | u).mean()), 3)]
    return R


def main(folder):
    D = load(Path(folder)); R = {"real": real(D)}; print(json.dumps(R["real"]), flush=True); q, s = D.Y.to_numpy("int64") * 12, D.sold_ym.to_numpy("int64"); year = ((s >= q) & (s < q + 12)).astype(float); later, early = ((s >= q + 6) & (s < q + 18)).astype(float), (s >= q) & (s < q + 6)
    sq = pd.factorize((D.x // 1000).astype("int64") * 10000 + (D.y // 1000).astype("int64"))[0]; nb = sq.max() + 1; draw = np.random.default_rng(3).poisson(1., (BOOT, nb)).astype(float); W = flags(D); own = (D.Y - D.bought).to_numpy(float); lg = logit(D.model_deploy_late.to_numpy(float))
    through, since_flight = (D.bought <= np.floor(D.day0)).to_numpy(), (D.bought > D.day1).to_numpy(); built = (D.ext_m2 + D.up_m2).to_numpy(float); rng = lambda a, b: [round(float(v), 3) for v in np.percentile((draw @ a) / (draw @ b), [2.5, 97.5])]                      # noqa: E731
    i = np.flatnonzero(through & ~early); r = pd.Series(lg[i]).groupby(D.Y.to_numpy()[i]).rank(pct=True).to_numpy(); cell = pd.factorize(sq[i].astype("int64") * 10000 + (D.Y.to_numpy("int64")[i] - 2019) * 1000 + np.minimum((r * 10).astype(int), 9) * 10 + np.digitize(own[i], [8, 12, 16, 20, 24]))[0]; n = np.bincount(cell)
    inside = lambda v: v - (np.bincount(cell, v) / n)[cell]; A = np.column_stack([inside(np.log(np.maximum(D.roof_m2.to_numpy(float)[i], 15))), inside(lg[i])]); G = np.linalg.inv(A.T @ A); Y = inside(later[i]); rate = later[i].mean(); R["owner"] = {}                    # noqa: E731
    for nm, v in [(SAY[c], W[c].to_numpy(float)[i]) for c in W] + [(t, ((built[i] >= a) & (built[i] < b)).astype(float)) for t, a, b in (("Built 6 to 15 m²", 6, 15), ("Built 15 to 30 m²", 15, 30), ("Built 30 m² or more", 30, 1e9))]:
        k = int(v.sum()); v = inside(v); v = v - A @ (G @ (A.T @ v)); a, b = np.bincount(sq[i], v * Y, nb), np.bincount(sq[i], v * v, nb) * rate; R["owner"][nm] = [round(float(a.sum() / b.sum()), 3), *rng(a, b), k]; print(nm, R["owner"][nm], flush=True)
    lv = np.empty(len(D))                                                                # only differences between homes count: the model's figure set to each year's level
    for y in D.Y.unique():
        m = (D.Y == y).to_numpy(); lo, hi = -3., 3.
        for _ in range(40):
            c = (lo + hi) / 2; lo, hi = (c, hi) if (1 / (1 + np.exp(-(lg[m] + c)))).mean() < year[m].mean() else (lo, c)
        lv[m] = 1 / (1 + np.exp(-(lg[m] + c)))
    g = pd.factorize(D.square + "|" + D.district.astype(str) + "|" + D.Y.astype(str))[0]; T = pd.Series(lg + 1e-9 * np.random.default_rng(0).random(len(lg))).groupby(g).rank(pct=True, ascending=False).to_numpy() <= .1; work = built >= 6; R["top"] = {}
    for nm, m in (("Owner there throughout, nothing built", through & ~work), ("Owner there throughout, extended or raised the roof", through & work), ("Bought it already extended", since_flight & work)):
        for tn, t in (("every home", np.ones(len(D), bool)), ("top tenth", T)):
            k = m & t; a, b = np.bincount(sq[k], year[k], nb), np.bincount(sq[k], lv[k], nb); R["top"][f"{nm} | {tn}"] = [round(float(a.sum() / b.sum()), 3), *rng(a, b), int(k.sum())]; print(nm, tn, R["top"][f"{nm} | {tn}"], flush=True)
    json.dump(R, open(OUT / "CHANGE_CHECKS.json", "w"), indent=1); pc = lambda v: f"{100 * v:+.0f}%"                                                     # noqa: E731
    md = ["# CHANGE_CHECKS: are the survey changes real, whose are they, and do they matter where it counts?", "", "## Real: planning approvals between the flights", "", "| Homes | Number | Extension seen | Roof raised | Either |", "|---|---|---|---|---|"] + [f"| {'No application on record' if k == 'no application' else 'Approved: ' + k.replace('_', ' ')} | {v[0]:,} | {v[1]:.0%} | {v[2]:.0%} | {v[3]:.0%} |" for k, v in R["real"].items()]
    md += ["", "Not every approval is built, and much building needs no application.", "", "## The owner: against owners in the same square kilometre, year, tenth of the model's figure and years owned", "", "Sales 6 to 18 months on, owners there through both flights.", "", "| Change | Sales | Home-years with it |", "|---|---|---|"] + [f"| {k} | {pc(v[0])} ({pc(v[1])} to {pc(v[2])}) | {v[3]:,} |" for k, v in R["owner"].items()]
    md += ["", "## The top tenth: sales as a multiple of the live model's figure", "", "| Homes | Every home | Top tenth |", "|---|---|---|"]
    for k in dict.fromkeys(k.split(" | ")[0] for k in R["top"]):
        a, b = R["top"][f"{k} | every home"], R["top"][f"{k} | top tenth"]; md.append(f"| {k} | {a[0]:.2f} ({a[1]:.2f} to {a[2]:.2f}), {a[3]:,} | {b[0]:.2f} ({b[1]:.2f} to {b[2]:.2f}), {b[3]:,} |")
    (OUT / "CHANGE_CHECKS.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
