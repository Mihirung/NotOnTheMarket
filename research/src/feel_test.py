"""Does how a place feels (beauty as people score it, command, the shape of the view, what fills it) say anything about price or the time of sale?

The comparisons were fixed before any result was seen.

price    sales 2015 to 2025 with at least one scored home in the postcode. First, what a step of each measure is worth inside a postcode sector, holding
         year and type, tenure, new build, the postcode's typical floor area and garden, and how crowded it is; and again with the view measures we already have held too.
         Then whether the price of homes in 10 km squares not seen is guessed better with the new measures added to the old.
timing   sellers 6 to 18 months after 1 January 2017 and 2018 (not yet listed on the day) found in the best tenth of each postcode district: size_late.py's test.

Usage: python feel_test.py price [steps]|timing     writes outputs/signals/FEEL_PRICE.json, FEEL_LATE.json
"""
import gc
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import view_feel as F

OUT = Path("research/outputs/signals"); FEEL = "research/data/signals/feel_postcode.parquet"
BEAUTY, COMMAND, SHAPE, FILL, CROWD = ["beauty", "beauty_mean"], F.COMMAND, F.SHAPE, F.FILL, ["homes_300", "homes_1km"]
OLD = ["u_horizon", "u_open", "u_long", "u_longest_km", "u_water", "u_tidal", "u_hills", "u_overlooked"]


def say(*a): print(*a, flush=True)


def floors():
    """Typical floor area of each postcode's homes, joined by property number."""
    f = pq.read_table("research/outputs/site5_cache/floor.parquet", columns=["uprn", "area"]).to_pandas(); f["area"] = np.exp(f.area.astype(float)); f = f[f.area.between(20, 1000)].groupby("uprn").area.last(); p = pq.read_table("research/data/ew_positions.parquet", columns=["uprn", "postcode"]).to_pandas(); p["postcode"] = p.postcode.astype("category")
    k = f.index.to_numpy(); i = np.minimum(np.searchsorted(k, p.uprn.to_numpy()), len(k) - 1); p["a"] = np.where(k[i] == p.uprn.to_numpy(), np.log(f.to_numpy()[i]), np.nan); return p.groupby("postcode", observed=True).a.mean().dropna().rename("log_floor")


def price():
    t = pd.read_parquet(FEEL).set_index("postcode").join(floors(), how="inner"); h = pd.read_parquet("research/data/signals/house_postcode.parquet", columns=["postcode", "garden", "storeys", "sun_equinox"] + OLD).drop_duplicates("postcode").set_index("postcode"); t = t.join(h, how="inner"); say(len(t), "postcodes")
    s = pq.read_table("research/data/live/transactions.parquet", columns=["year", "price", "ptype", "is_new", "leasehold", "postcode"], filters=[("year", ">=", 2015), ("year", "<=", 2025)]).to_pandas(); s = s.sample(5_000_000, random_state=11) if len(s) > 5_000_000 else s; s["postcode"] = s.postcode.astype(str); s = s[s.price.between(20000, 2e7) & (s.ptype.astype(str) != "O")]; s = s.join(t, on="postcode", how="inner").reset_index(drop=True); say(len(s), "sales")
    sec = pd.factorize(s.postcode.str.slice(0, -2))[0]; y = np.log(s.price.to_numpy(float)); yt = pd.factorize(s.year.astype(str) + s.ptype.astype(str))[0]; s["garden"] = np.log1p(s.garden.clip(lower=0)); s["log300"], s["log1k"] = np.log1p(s.homes_300), np.log1p(s.homes_1km)
    dm = lambda v: (lambda a: a - pd.Series(a).groupby(sec).transform("mean").to_numpy())(np.where(np.isfinite(v), v, np.nanmean(v)).astype(float)); D = np.column_stack([dm((yt == k).astype(float)) for k in range(1, yt.max() + 1)] + [dm(s.is_new.to_numpy(float)), dm(s.leasehold.to_numpy(float)), dm(s.log_floor.to_numpy()), dm(s.garden.to_numpy())]); C = np.column_stack([dm(s[c].to_numpy(float)) for c in ("log300", "log1k")]); V = np.column_stack([dm(s[c].to_numpy(float)) for c in OLD]); yd = dm(y)
    blk = np.random.default_rng(2).permutation(sec.max() + 1)[sec] % 100                  # whole sectors together: neighbours are alike
    res = dict(sales=len(s), postcodes=int(s.postcode.nunique()), per_step={})

    def prep(X):
        A = [X[blk == b].T @ X[blk == b] for b in range(100)]; g = [X[blk == b].T @ yd[blk == b] for b in range(100)]; return A, g
    full = np.column_stack([D, C, V]); nD, nC, nV = D.shape[1], C.shape[1], V.shape[1]; w = np.random.default_rng(3).poisson(1., (200, 100)).astype(float); mats = {}
    G = np.stack([full[blk == b].T @ full[blk == b] for b in range(100)]); gy = np.stack([full[blk == b].T @ yd[blk == b] for b in range(100)])
    for c in BEAUTY + COMMAND + SHAPE + FILL + CROWD[:1]:
        v = s[c].to_numpy(float); sd = np.nanstd(v); x = dm(v / sd); gx = np.stack([full[blk == b].T @ x[blk == b] for b in range(100)]); xx = np.array([x[blk == b] @ x[blk == b] for b in range(100)]); xy = np.array([x[blk == b] @ yd[blk == b] for b in range(100)]); r = {}
        for name, idx in (("size_held", np.arange(nD)), ("and_crowding_held", np.arange(nD + nC)), ("and_old_views_held", np.arange(nD + nC + nV))):
            def b(wt):
                A = np.tensordot(wt, G[:, idx][:, :, idx], 1); q = wt @ gx[:, idx]; sol = np.linalg.solve(A + 1e-6 * np.eye(len(idx)), np.column_stack([q, wt @ gy[:, idx]])); return (wt @ xy - q @ sol[:, 1]) / (wt @ xx - q @ sol[:, 0])
            e = b(np.ones(100)); d = [b(k) for k in w]; pc = lambda z: round(float(100 * (np.exp(z) - 1)), 2); r[name] = [pc(e), pc(np.percentile(d, 2.5)), pc(np.percentile(d, 97.5))]
        res["per_step"][c] = r; say(c, r)
    # the most beautiful tenth of postcodes inside each sector, against the middle
    n = pd.Series(s.beauty).groupby(sec).rank(pct=True).to_numpy(); X = np.column_stack([D, C] + [dm(((n > a) & (n <= b)).astype(float)) for a, b in ((0, .1), (.1, .3), (.3, .45), (.55, .7), (.7, .9), (.9, 1.01))]); beta = np.linalg.lstsq(X, yd, rcond=None)[0][-6:]; res["tenths_within_sector_vs_middle_pct"] = dict(zip(["bottom tenth", "10 to 30", "30 to 45", "55 to 70", "70 to 90", "top tenth"], np.round(100 * (np.exp(beta) - 1), 2).tolist())); say(res["tenths_within_sector_vs_middle_pct"])
    if "steps" in sys.argv:                                     # only the first part, with the second part's earlier figures kept
        f = OUT / "FEEL_PRICE.json"; old = json.loads(f.read_text()) if f.exists() else {}; old.update(res); f.write_text(json.dumps(old, indent=1)); return
    (OUT / "FEEL_PRICE.json").write_text(json.dumps(res, indent=1))                       # kept even if the next part is stopped
    del full, D, C, V, X, G, gy; gc.collect(); unseen(s, res)


def unseen(s, res):
    """Out of sample: 10 km squares not seen. 600,000 sales keep it to about 3 GB."""
    u = s.sample(600_000, random_state=5).reset_index(drop=True) if len(s) > 600_000 else s; xy = pq.read_table("research/data/ew_positions.parquet", columns=["postcode", "x", "y"]).to_pandas(); xy["postcode"] = xy.postcode.astype("category"); xy = xy.groupby("postcode", observed=True)[["x", "y"]].mean(); u = u.join(xy, on="postcode"); ar = pd.read_parquet("research/data/signals/area_postcode.parquet").drop_duplicates("postcode").set_index("postcode").drop(columns=["x", "y"], errors="ignore").select_dtypes("number"); u = u.join(ar, on="postcode", rsuffix="_a")
    cell = (u.x // 10000).fillna(0).astype(int) * 1000 + (u.y // 10000).fillna(0).astype(int); fold = cell.map({c: k % 4 for k, c in enumerate(np.random.default_rng(7).permutation(cell.unique()))}).to_numpy(); yy = np.log(u.price.to_numpy(float)); u["type"] = pd.factorize(u.ptype.astype(str))[0]; u["new"], u["lease"] = u.is_new.astype(float), u.leasehold.astype(float)
    base = ["year", "type", "new", "lease", "log_floor", "garden", "storeys", "x", "y", "log300", "log1k", "sun_equinox"] + OLD + list(ar.columns); par = dict(objective="l2", learning_rate=.1, num_leaves=127, min_data_in_leaf=200, feature_fraction=.6, bagging_fraction=.7, bagging_freq=1, verbose=-1, seed=7, num_threads=4); E = {}
    for name, cols in (("old", base), ("with_beauty", base + BEAUTY), ("with_all", base + BEAUTY + COMMAND + SHAPE + FILL)):
        o = np.zeros(len(u)); Z = u[cols].to_numpy(np.float32)
        for k in range(4): o[fold == k] = lgb.train(par, lgb.Dataset(Z[fold != k], yy[fold != k]), 300).predict(Z[fold == k])
        E[name] = np.abs(yy - o); say(name, "typical miss", round(float(np.median(E[name])), 4), "squared", round(float(1 - ((yy - o) ** 2).mean() / yy.var()), 4))
    c = cell.to_numpy(); ub, inv = np.unique(c, return_inverse=True); m = {k: np.bincount(inv, v) for k, v in E.items()}; cn = np.bincount(inv); rg = np.random.default_rng(1); res["unseen_squares"] = {k: round(float(v.mean()), 4) for k, v in E.items()}
    for k in ("with_beauty", "with_all"):
        d = [(lambda w: ((m[k] - m["old"]) * w).sum() / (cn * w).sum())(rg.poisson(1., len(ub))) for _ in range(500)]; res["unseen_squares"][k + " less old"] = [round(float((m[k] - m["old"]).sum() / cn.sum()), 5)] + [round(float(v), 5) for v in np.percentile(d, [2.5, 97.5])]
    (OUT / "FEEL_PRICE.json").write_text(json.dumps(res, indent=1)); say(json.dumps(res["unseen_squares"]))


def timing():
    import local_eval as LE
    import match_test as MT
    import screen_catb as SC
    import screen_late as SL
    import stack_late as ST
    t = LE.load_test(SL.PANEL); keep = t["year"] <= 2018; ym = SL.end_ym()[keep]; tk = {k: v[keep] for k, v in t.items()}; year = tk["year"].astype("int64"); start = year * 12; rows = SC.test_rows()[keep]
    import panel2 as P2
    tx = P2.Panel("research/data/transactions.parquet", verbose=False); post = tx.pc_names[tx.pc[rows]]; del tx
    f = pd.read_parquet(FEEL).set_index("postcode"); X = f.reindex(post).to_numpy(np.float32); cols = list(f.columns); say("test homes with a score", round(float(np.isfinite(X[:, 0]).mean()), 3)); pick = lambda q: [cols.index(c) for c in q]
    SETS = {"none": [], "beauty": BEAUTY, "command": COMMAND, "shape": SHAPE, "fill": FILL, "all": BEAUTY + COMMAND + SHAPE + FILL + CROWD}; PAIRS = [(k, "none") for k in SETS if k != "none"]
    p = np.load(SL.LAB / "preds" / f"{SL.CUR}@100.npy")[keep]; cert = np.vstack([np.load(SL.PANEL / f"R_EPC_{c}.npy")[np.load(SL.PANEL / f"year_{c}.npy") >= 2017] for c in (0, 1)]).astype("float32")[keep]
    later = ((ym >= start + 6) & (ym < start + 18)).astype(float); far = ((ym >= start + 9) & (ym < start + 18)).astype(float); early = ((ym >= start) & (ym < start + 6)).astype(float); base = np.column_stack([ST.logit(p), tk["tenure"].astype(float), cert]); S = {}
    for n, c in SETS.items():
        Z = np.column_stack([base, X[:, pick(c)]]) if c else base
        for s in MT.SEEDS:
            o = np.empty(len(later)); par = {**ST.PAR, "objective": "binary", "seed": s}
            for a, b in ((2017, 2018), (2018, 2017)): m = lgb.train(par, lgb.Dataset(Z[year == a], later[year == a], init_score=Z[year == a, 0]), ST.ROUNDS); o[year == b] = Z[year == b, 0] + m.predict(Z[year == b], raw_score=True)
            S[n, s] = o
        say(n, "scored")
    MT.SETS, MT.PAIRS = tuple(SETS), PAIRS; MT.SHARED["a"] = (tk, S, later, far, early); R = dict(homes=len(later), later_sellers=int(later.sum()), bands={})
    with get_context("fork").Pool(3) as pool:
        for name, r in pool.imap(MT.band, LE.TENURE): R["bands"][name] = r; say(name, json.dumps(r["later"]))
    (OUT / "FEEL_LATE.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    {"price": price, "timing": timing}[sys.argv[1]]()
