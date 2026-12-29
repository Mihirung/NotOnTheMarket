"""Does the chance we show match what happened? Sold against expected, group by group, on two past years.

The score is judged elsewhere by who it ranks first. Here the question is whether 10% means one in ten: along the chance
itself, and for kinds of home a buyer would pick out (type, years owned, value, floor area, land). The live design is rebuilt
for 2017 and 2018, each year scored by what the other taught (match_test.py's step with the certificates now in use). The
national level is set to each year's own, because the level is the market's and moves for every home alike.

A group's ratio is sold / expected: 1.00 is right, below 1 we promise too much. A correction is worth making only where both
years lean the same way and the pair is clear of 1. The last table tries one on land: learned on one year, used on the other.

Writes outputs/signals/CHANCE_CHECK.json and .md. About three minutes, after size_late.py columns.
Usage: PYTHONPATH=research/src python research/src/chance_check.py
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

import home_place as HP
import local_eval as LE
import match_test as MT
import panel2 as P2
import screen_catb as SC
import screen_late as SL
import stack_late as ST
from size_late import COLS, LAB, OUT, PANEL

LAND = [0, 100, 200, 500, 1000, 2000, 4047, 1e9]
M2 = [0, 50, 70, 90, 110, 140, 180, 1e5]


def setting(p, y):
    """The chances with their level moved so they add up to what sold."""
    lo, hi = -3., 3.
    for _ in range(40):
        c = (lo + hi) / 2; lo, hi = (c, hi) if (1 / (1 + np.exp(-(p + c)))).mean() < y.mean() else (lo, c)
    return 1 / (1 + np.exp(-(p + c)))


def table(group, y, e, year):
    d = pd.DataFrame({"g": group, "y": y, "e": e, "yr": year}); a = d.groupby("g", observed=True).agg(n=("y", "size"), sold=("y", "mean"), said=("e", "mean"), k=("y", "sum")); q = d.groupby(["g", "yr"], observed=True).agg(y=("y", "mean"), e=("e", "mean")); r = (q.y / q.e).unstack()
    return [[str(i), int(v.n), round(v.sold * 100, 2), round(v.said * 100, 2), round(v.sold / v.said, 3), round(1.96 / np.sqrt(max(v.k, 1)), 3), *[round(float(r.loc[i, z]), 3) for z in (2017, 2018)]] for i, v in a.iterrows()]


def main():
    t = LE.load_test(PANEL); keep = t["year"] <= 2018; ym = SL.end_ym()[keep]; tk = {k: v[keep] for k, v in t.items()}; year = tk["year"].astype("int64"); start = year * 12; p = np.load(LAB / "preds" / f"{SL.CUR}@100.npy")[keep]
    cert = np.vstack([np.load(PANEL / f"R_EPC_{c}.npy")[np.load(PANEL / f"year_{c}.npy") >= 2017] for c in (0, 1)]).astype("float32")[keep]; X = np.load(PANEL / "test_SIZE.npy"); y = ((ym >= start + 6) & (ym < start + 18)).astype(float)
    base = np.column_stack([ST.logit(p), tk["tenure"].astype(float), cert]); raw = np.zeros(len(y))
    for a, b in ((2017, 2018), (2018, 2017)):
        for s in MT.SEEDS[:2]:
            m = lgb.train({**ST.PAR, "objective": "binary", "seed": s}, lgb.Dataset(base[year == a], y[year == a], init_score=base[year == a, 0]), ST.ROUNDS); raw[year == b] += (base[year == b, 0] + m.predict(base[year == b], raw_score=True)) / 2
    del cert, base; e = np.zeros(len(y))
    for a in (2017, 2018):
        e[year == a] = setting(raw[year == a], y[year == a])
    HP.say("scored"); tx = P2.Panel("research/data/transactions.parquet", verbose=False); rows = SC.test_rows()[keep]; d, by = tx.oc[rows], np.asarray(tx.year)[rows] - P2.Y0; value = tx.price[rows] * tx.d_med[d, 2016 - P2.Y0] / np.maximum(tx.d_med[d, by], 1); kind = tx.ptype[rows]; del tx; HP.say("types and values")
    area, plot = np.exp(X[:, COLS.index("area")]), np.exp(X[:, COLS.index("plot")]); top = np.zeros(len(y), bool)
    for a in (2017, 2018):
        top[year == a] = e[year == a] >= np.quantile(e[year == a], .75)
    G = {"The chance itself": pd.cut(e, [0, .01, .02, .03, .04, .05, .06, .08, .10, .15, 1]), "Type": pd.Categorical.from_codes(np.where(kind < 0, -1, kind), ["Detached", "Semi", "Terraced", "Flat"]), "Years owned": pd.cut(tk["tenure"], [-1, 0, 2, 4, 7, 10, 15, 20, 99]),
         "Value in 2017 (GBP 000)": pd.cut(value / 1000, [0, 100, 150, 200, 300, 400, 600, 1000, 2000, 1e6]), "Floor area (m2)": pd.cut(area, M2), "Land (m2, houses)": pd.cut(plot, LAND)}
    R = {}
    for n, g in G.items():
        R[n] = {"all": table(g, y, e, year), "top_quarter": table(pd.Series(g)[top].reset_index(drop=True), y[top], e[top], year[top])}
    # a correction for land, learned on one year and used on the other: a factor on the odds for each step of size
    q = pd.cut(plot, LAND, labels=False); fixed = np.log(e / (1 - e))
    for a, b in ((2017, 2018), (2018, 2017)):
        for k in range(len(LAND) - 1):
            i, j = (year == a) & (q == k), (year == b) & (q == k); fixed[j] += np.log(y[i].mean() / (1 - y[i].mean())) - np.log(e[i].mean() / (1 - e[i].mean()))
    f = np.empty(len(y))
    for a in (2017, 2018):
        f[year == a] = setting(fixed[year == a], y[year == a])
    R["Land, corrected from the other year"] = {"all": table(G["Land (m2, houses)"], y, f, year), "top_quarter": table(pd.Series(G["Land (m2, houses)"])[top].reset_index(drop=True), y[top], f[top], year[top])}
    ll = lambda v: float(-(y * np.log(v) + (1 - y) * np.log(1 - v)).mean()); R["log_loss"] = {"as now": round(ll(e), 6), "land corrected": round(ll(f), 6)}; json.dump(R, open(OUT / "CHANCE_CHECK.json", "w"), indent=1)                 # noqa: E731
    md = ["# Does the chance we show match what happened?", "", "Sold against expected on 2.6 million homes, test years 2017 and 2018, each scored by what the other taught, with the national level set to", "each year's own. A ratio of 1.00 is right; below it we promise too much. The margin is 95%, on the ratio.", ""]
    for n, v in R.items():
        if n == "log_loss":
            continue
        for w, l in (("all", "every home"), ("top_quarter", "the top quarter, as on the map")):
            md += [f"## {n}: {l}", "", "| | Homes | Sold | We said | Ratio | Margin | 2017 | 2018 |", "|---|---|---|---|---|---|---|---|"] + [f"| {a} | {c:,} | {s}% | {x}% | {r} | ±{m} | {u} | {z} |" for a, c, s, x, r, m, u, z in v[w]] + [""]
    md += [f"Log loss: {R['log_loss']}", ""]; (OUT / "CHANCE_CHECK.md").write_text("\n".join(md)); print("\n".join(md))


if __name__ == "__main__":
    main()
