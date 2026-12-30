"""Do an address's quirks, or the calendar of a purchase, say when a home sells? House number 13, a name instead of a number,
Closes and Lanes, the month it was bought, anniversaries of the purchase (two- and five-year mortgage deals ending), a price
full of 8s. National test homes, scored each 1 January of 2017 and 2018 by the live model (the one aimed at later sales); sellers completing six to
eighteen months later. Each quirk alone, on top of the model's figure and the years owned; then all of them together.

    python quirks_test.py        writes research/outputs/signals/QUIRKS.json and .md
"""
import gc
import glob
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import local_eval as LE
import screen_late as SL
from micro_test import additive, logit, top
from panel2 import Panel, chunk_rows

KINDS = ("close", "avenue", "lane", "road", "street", "drive", "crescent", "gardens", "court", "way", "terrace", "place", "grove", "hill", "view", "mews", "green", "park", "square", "row")


def main():
    t0 = time.time(); t = LE.load_test(SL.PANEL); ym = SL.end_ym(); panel = Panel(SL.TX, verbose=False); rows = []
    for c in (0, 1):
        r, yr, _, _, _ = chunk_rows(panel, c); rows.append(r[(yr >= 2017) & (yr <= 2019)])
    rows = np.concatenate(rows); keep = t["year"] <= 2018; rows, ym, year = rows[keep], ym[keep], t["year"][keep].astype("int64"); p = np.load(SL.LAB / "preds" / f"{SL.CUR}+EPC@100~late.npy")[keep]; ten = t["tenure"][keep].astype(float); block = t["block"][keep].astype("int64"); dist = t["oc"][keep] if "oc" in t else t["district"][keep]
    y = ((ym >= year * 12 + 6) & (ym < year * 12 + 18)).astype(float); key = panel.key[rows]; bought = panel.year[rows].astype("int64") * 12 + panel.month[rows] - 1; price = panel.price[rows].astype("int64") if hasattr(panel, "price") else np.zeros(len(rows), "int64")
    del panel, rows, t
    print(len(y), "home-years", int(y.sum()), "later sellers", round(time.time() - t0), "s", flush=True)
    K = pa.array(np.unique(key)); A = []
    for f in sorted(glob.glob("research/data/live/addresses/pp-*.parquet")):
        if int(f[-12:-8]) > 2019:
            continue
        P = pq.ParquetFile(f)
        for i in range(P.num_row_groups):
            g = P.read_row_group(i); g = g.filter(pc.is_in(g["key"], value_set=K)); A.append(pd.DataFrame({"key": g["key"].to_numpy(), "own": g["own"].cast(pa.string()).to_pylist(), "line": g["line"].cast(pa.string()).to_pylist()}))
    A = pd.concat(A).drop_duplicates("key", keep="last").set_index("key").reindex(key); known = A.own.notna().to_numpy(); own, line = A.own.fillna("").str.lower(), A.line.fillna("").str.lower(); print("address known", round(known.mean(), 4), round(time.time() - t0), "s", flush=True)
    num = pd.to_numeric(own.str.extract(r"(\d+)[a-z]?$")[0], errors="coerce").to_numpy(); street = line.str.split(",").str[0]; last = street.str.split().str[-1]; flat = own.str.contains("flat|apartment|,").to_numpy(); X = {}
    X["Number 13"] = num == 13; X["Number 12A or 14A"] = own.str.fullmatch(r"1[24]a").to_numpy(); X["A name, no number"] = known & ~np.isfinite(num); X["Even number"] = np.where(np.isfinite(num), num % 2 == 0, np.nan); X["Number 1"] = num == 1; X["Number over 100"] = num > 100; X["Number holds an 8"] = own.str.contains("8").to_numpy() & ~flat; X["Number holds a 4"] = own.str.contains("4").to_numpy() & ~flat
    X["The Old ..."] = own.str.startswith("the old ").to_numpy(); X["... Cottage"] = own.str.contains("cottage").to_numpy(); X["... Farm or Barn"] = own.str.contains("farm|barn").to_numpy(); X["View in the name"] = (own + " " + street).str.contains(r"\bview|vista|outlook").to_numpy()
    X.update({"On a " + k.title(): (last == k).to_numpy() for k in KINDS}); X["Named after a tree"] = street.str.contains(r"\b(?:oak|elm|ash|beech|willow|cedar|chestnut|birch|lime|poplar|maple|laurel|holly)").to_numpy(); X["Royal street name"] = street.str.contains(r"\b(?:king|queen|royal|prince|princess|victoria|albert|george|windsor)").to_numpy(); X["Church or chapel street"] = street.str.contains(r"\b(?:church|chapel|vicarage|abbey|priory)").to_numpy()
    del A, own, line, street, last, flat; gc.collect()
    held = year * 12 - bought                                                                                                                               # months owned on the scoring day
    X.update({f"Bought in {n}": (bought % 12 == i) for i, n in enumerate("January February March April May June July August September October November December".split())})
    for n, m in (("two", 24), ("three", 36), ("five", 60), ("ten", 120)):
        X[f"A {n}-year deal ends in the window"] = (held + 6 <= m) & (m < held + 18) & (held > 0)
    q = pd.Series(price).astype(str); X["Paid a price of 8s (88 or 888)"] = q.str.contains("88").to_numpy(); X["Paid a round £50,000"] = (price % 50000 == 0) & (price > 0); X["Paid to the odd pound"] = (price % 500 != 0)
    base = logit(p); base += np.log(y.mean() / (1 - y.mean())) - logit(np.array([p.mean()]))[0]; T = np.log1p(np.maximum(held, 0) / 12.); Q = np.column_stack([np.ones(len(y)), base, T, T ** 2, T ** 3, np.exp(-held / 12.), np.exp(-held / 36.)]); w = np.zeros(Q.shape[1]); w[1] = 1
    for _ in range(8):
        z = 1 / (1 + np.exp(-Q @ w)); W = z * (1 - z); w += np.linalg.solve((Q * W[:, None]).T @ Q, Q.T @ (y - z))
    z = 1 / (1 + np.exp(-Q @ w)); W = z * (1 - z); S = np.linalg.solve((Q * W[:, None]).T @ Q, (Q * W[:, None]).T); draw = np.random.default_rng(3).poisson(1., (400, LE.N_BLOCKS)).astype(float); R = {"home_years": len(y), "later_sellers": int(y.sum()), "one": {}}
    for n, v in X.items():
        v = np.asarray(v, float); share = float(np.nanmean(v)); v = np.where(np.isfinite(v), v, share); u = v - Q @ (S @ v); a, b = np.bincount(block, u * (y - z), LE.N_BLOCKS), np.bincount(block, u * u * W, LE.N_BLOCKS); d = [np.exp(k) for k in (a.sum() / b.sum(), *np.percentile((draw @ a) / (draw @ b), [2.5, 97.5]))]
        early = year == 2017; same = np.sign((u * (y - z))[early].sum()) == np.sign((u * (y - z))[~early].sum()); R["one"][n] = [round(100 * share, 2)] + [round(float(100 * (k - 1)), 1) for k in d] + [bool(same)]
    o = sorted(R["one"].items(), key=lambda k: -abs(k[1][1]))
    for n, v in o:
        print(f"{n:38s} {v[0]:6.2f}% of homes  {v[1]:+6.1f}% ({v[2]:+.1f} to {v[3]:+.1f}) both years {v[4]}")
    del Q, W, z, S, q; gc.collect(); Z0 = np.column_stack([base, held]).astype("float32"); Z1 = np.empty((len(y), len(X) + 4), "float32"); Z1[:, :2] = Z0; Z1[:, 2], Z1[:, 3] = num, bought % 12
    for j, k in enumerate(list(X)):
        Z1[:, 4 + j] = X.pop(k)
    par = {**__import__("micro_test").PAR, "min_data_in_leaf": 1000}; res = {}; L = {}; SC = {}
    for nm, Z in (("second", Z0), ("quirks", Z1)):
        s = np.empty(len(y))
        for a, b in ((2017, 2018), (2018, 2017)):
            m = lgb.train({**par, "seed": 1}, lgb.Dataset(Z[year == a], y[year == a], init_score=base[year == a]), 200); s[year == b] = base[year == b] + m.predict(Z[year == b], raw_score=True)
        SC[nm] = s
    C = np.column_stack([np.ones(len(y)), base, T, T ** 2, T ** 3, np.exp(-held / 12.), np.exp(-held / 36.)]).astype("float32")
    for nm, V in (("plain", Z1[:, :0]), ("plain_quirks", Z1[:, 4:])):
        SC[nm] = np.empty(len(y))
        for a in (2017, 2018):
            SC[nm][year != a] = additive(C, V, y, year == a)
    for nm, s in SC.items():
        m = top(s, pd.factorize(pd.Series(dist).astype(str) + "|" + pd.Series(year).astype(str))[0]); f = [np.bincount(block, v, LE.N_BLOCKS) for v in (y * m, m.astype(float), y, np.ones(len(y)))]; res[nm] = float((f[0].sum() / f[1].sum()) / (f[2].sum() / f[3].sum())); L[nm] = ((draw @ f[0]) / (draw @ f[1])) / ((draw @ f[2]) / (draw @ f[3]))
    d = L["quirks"] - L["second"]; R["sets"] = {**{k: round(v, 3) for k, v in res.items()}, "gain": [round(float(v), 3) for v in (res["quirks"] - res["second"], *np.percentile(d, [2.5, 97.5]))], "additive_gain": [round(float(v), 3) for v in (res["plain_quirks"] - res["plain"], *np.percentile(L["plain_quirks"] - L["plain"], [2.5, 97.5]))]}; print(json.dumps(R["sets"]), round(time.time() - t0), "s"); json.dump(R, open(SL.OUT / "QUIRKS.json", "w"), indent=1); G = R["sets"]["gain"]; A2 = R["sets"]["additive_gain"]
    md = ["# QUIRKS: odd facts of an address and of the day it was bought", "", __doc__.split("\n\n")[0].replace("\n", " "), "", f"**Verdict:** {'they find more later sellers and the range is clear of zero' if max(G[1], A2[1]) > 0 else 'together they do not find more later sellers, with trees or with a plain additive step'}. Best tenth of each district, times random: {res['second']:.3f} without, {res['quirks']:.3f} with, {G[0]:+.3f} ({G[1]:+.3f} to {G[2]:+.3f}). With a plain additive step in place of the trees: {res['plain']:.3f} without, {res['plain_quirks']:.3f} with, {A2[0]:+.3f} ({A2[1]:+.3f} to {A2[2]:+.3f}).", "", f"{len(y):,} home-years, {int(y.sum()):,} later sellers.", "", "| Quirk | Homes | Odds of selling | Same way in both years |", "|---|---|---|---|"] + [f"| {n} | {v[0]:.2f}% | {v[1]:+.1f}% ({v[2]:+.1f} to {v[3]:+.1f}) | {'yes' if v[4] else 'no'} |" for n, v in o]
    (SL.OUT / "QUIRKS.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
