"""Do the 360 degree scene vectors (scene.py) say anything about price or the time of sale that we do not already have?

Comparisons fixed before any result was seen. In both, each home's own vector is used where we know which house it is; the placebo is the vector of a random other home in the
same postcode district, which carries the area but not the view.

price    a million sales 2015 to 2025 at known homes: does the price of homes in 10 km squares not seen get closer when the vectors join floor area, type, garden, crowding, sun,
         area facts, place and the view measures we already have? And for homes with an earlier sale, when that sale is known too: does the vector say anything about how the price moved?
timing   sellers 6 to 18 months after 1 January 2017 and 2018 (not yet listed on the day) found in the best tenth of each postcode district: the test in size_late.py

Usage: PYTHONPATH=research/src python research/src/scene_test.py price|again|timing <dir with home_x.npy, want.npy, price_rows.parquet, timing_uprn.npy>
Writes outputs/signals/SCENE_PRICE.json, SCENE_AGAIN.json, SCENE_LATE.json
"""
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUT = Path("research/outputs/signals"); SIG = "research/data/signals/{}_postcode.parquet"
OLD = ["u_horizon", "u_open", "u_long", "u_longest_km", "u_water", "u_tidal", "u_hills", "u_overlooked"]; UP = 40; T = 2


def say(*a): print(*a, flush=True)


def vectors(d, uprn):
    """Each home's own vector, NaN where we do not know the house."""
    w = np.load(d + "/want.npy"); X = np.load(d + "/home_x.npy", mmap_mode="r"); ok = np.load(d + "/home_ok.npy"); i = np.minimum(np.searchsorted(w, uprn), len(w) - 1); t = (w[i] == uprn) & (ok[i] > 0); Z = np.full((len(uprn), X.shape[1]), np.nan, np.float32); o = np.argsort(i[t]); r = np.nonzero(t)[0][o]; Z[r] = X[i[t][o]]; return Z


def shuffle(Z, group, seed=3):
    """The same vectors, handed to another home in the same group."""
    rng = np.random.default_rng(seed); ok = np.nonzero(np.isfinite(Z[:, 0]))[0]; g = group[ok]; a = ok[np.lexsort((rng.random(len(ok)), g))]; b = ok[np.lexsort((rng.random(len(ok)), g))]; P = np.full_like(Z, np.nan); P[a] = Z[b]; return P


def sales(d, n):
    r = pd.read_parquet(d + "/price_rows.parquet"); s = pq.read_table("research/data/live/transactions.parquet", columns=["key", "year", "price", "ptype", "is_new", "leasehold", "postcode"], filters=[("year", ">=", 2015), ("year", "<=", 2025)]).to_pandas(); s = r.merge(s, on=["key", "year"]).drop_duplicates(["key", "year"]); s = s[s.price.between(30_000, 5_000_000)]; s["postcode"] = s.postcode.astype(str); s = s.sample(min(n, len(s)), random_state=2).reset_index(drop=True)
    f = pq.read_table("research/outputs/site5_cache/floor.parquet", columns=["uprn", "area"]).to_pandas(); f = f[f.uprn.isin(s.uprn)].groupby("uprn").area.last(); s["floor"] = f.reindex(s.uprn).to_numpy(); xy = pq.read_table("research/data/ew_positions.parquet", columns=["uprn", "x", "y"]).to_pandas(); xy = xy[xy.uprn.isin(s.uprn)].drop_duplicates("uprn").set_index("uprn"); s[["x", "y"]] = xy.reindex(s.uprn).to_numpy()
    for name, cols in (("house", ["garden", "storeys", "sun_equinox", "garden_clear", "plot_open"] + OLD), ("feel", ["homes_300", "homes_1km"]), ("amenity", None), ("access", None), ("stock", None), ("pd", ["listed_share", "flat_share"]), ("area", ["imd_rank", "rural"])):
        q = pq.read_table(SIG.format(name), columns=None if cols is None else ["postcode"] + cols).to_pandas().drop_duplicates("postcode").set_index("postcode"); s = s.join(q.astype("float32"), on="postcode")
    return s.reset_index(drop=True)


def folds(s):
    c = (s.x // 10000).fillna(0).astype(int) * 1000 + (s.y // 10000).fillna(0).astype(int); return c.to_numpy(), c.map({v: k % 4 for k, v in enumerate(np.random.default_rng(7).permutation(c.unique()))}).to_numpy()


def compare(s, sets, yy, rounds, seed=7):
    c, fold = folds(s); par = dict(objective="l2", learning_rate=.1, num_leaves=127, min_data_in_leaf=200, feature_fraction=.5, bagging_fraction=.7, bagging_freq=1, verbose=-1, seed=seed, num_threads=T, max_bin=127); E = {}; out = {}
    for name, Z in sets.items():
        o = np.zeros(len(yy))
        for k in range(4): o[fold == k] = lgb.train(par, lgb.Dataset(Z[fold != k], yy[fold != k]), rounds).predict(Z[fold == k])
        E[name] = np.abs(yy - o); out[name] = dict(average_miss=round(float(E[name].mean()), 5), typical_miss=round(float(np.median(E[name])), 5)); say(name, out[name])
    ub, inv = np.unique(c, return_inverse=True); cn = np.bincount(inv); rg = np.random.default_rng(1); W = rg.poisson(1., (500, len(ub))).astype(float); base = next(iter(sets)); m = {k: np.bincount(inv, v) for k, v in E.items()}
    for a, b in [(k, base) for k in sets if k != base] + [("own view", "another home's view")]:
        if a in m and b in m: d = (W @ (m[a] - m[b])) / (W @ cn); out[f"{a} less {b}"] = [round(float((m[a] - m[b]).sum() / cn.sum()), 5)] + [round(float(v), 5) for v in np.percentile(d, [2.5, 97.5])]; say(f"{a} less {b}", out[f"{a} less {b}"])
    return out


def price(d, n=400_000):
    s = sales(d, n); Z = vectors(d, s.uprn.to_numpy()); s["t"] = pd.factorize(s.ptype.astype(str))[0]; s["new"], s["lease"] = s.is_new.astype(float), s.leasehold.astype(float); cols = [c for c in s.columns if c not in ("key", "uprn", "price", "ptype", "is_new", "leasehold", "postcode")]; B = s[cols].to_numpy(np.float32); say(len(s), "sales; own view known", round(float(np.isfinite(Z[:, 0]).mean()), 3), "facts already held", len(cols)); g = pd.factorize(s.postcode.str.split(" ").str[0])[0]
    r = compare(s, {"facts we hold": B, "another home's view": np.hstack([B, shuffle(Z, g)]), "own view": np.hstack([B, Z])}, np.log(s.price.to_numpy(float)), 250); (OUT / "SCENE_PRICE.json").write_text(json.dumps(dict(sales=len(s), **r), indent=1))


def again(d, n=400_000):
    """The second sale of a home, the first being known: how our live price works."""
    r = pd.read_parquet(d + "/price_rows.parquet"); t = pq.read_table("research/data/live/transactions.parquet", columns=["key", "year", "month", "price"]).to_pandas(); t = t[t.key.isin(r.key)].sort_values(["key", "year", "month"]); t["before"] = t.groupby("key").price.shift(); t["when"] = t.groupby("key").year.shift(); t = t[t.before.notna() & (t.year >= 2015)][["key", "year", "before", "when"]].drop_duplicates(["key", "year"])
    s = sales(d, 1_000_000).merge(t, on=["key", "year"]); s = s[(s.before > 20_000) & (s.price / s.before).between(.3, 12)].sample(min(n, len(s)), random_state=1).reset_index(drop=True); s["t"] = pd.factorize(s.ptype.astype(str))[0]; s["lb"] = np.log(s.before); s["gap"] = s.year - s.when; s["lease"] = s.leasehold.astype(float); cols = [c for c in s.columns if c not in ("key", "uprn", "price", "ptype", "is_new", "leasehold", "postcode", "before")]; B = s[cols].to_numpy(np.float32); Z = vectors(d, s.uprn.to_numpy()); g = pd.factorize(s.postcode.str.split(" ").str[0])[0]; say(len(s), "second sales")
    r = compare(s, {"facts we hold": B, "another home's view": np.hstack([B, shuffle(Z, g)]), "own view": np.hstack([B, Z])}, np.log(s.price.to_numpy(float)) - s.lb.to_numpy(), 250); (OUT / "SCENE_AGAIN.json").write_text(json.dumps(dict(sales=len(s), **r), indent=1))


def focus(d, n=400_000):
    """A second try, decided after the first: 56 extra columns cost more in noise than they bring, so here the facts we hold speak first and the vector only learns from what they got
    wrong, in small, heavily held-back steps. Same homes, same unseen squares, same placebo."""
    res = {}
    for what in ("price", "again"):
        s = sales(d, n if what == "price" else 1_000_000)
        if what == "again": t = pq.read_table("research/data/live/transactions.parquet", columns=["key", "year", "month", "price"]).to_pandas(); t = t[t.key.isin(s.key)].sort_values(["key", "year", "month"]); t["before"] = t.groupby("key").price.shift(); t["when"] = t.groupby("key").year.shift(); t = t[t.before.notna() & (t.year >= 2015)][["key", "year", "before", "when"]].drop_duplicates(["key", "year"]); s = s.merge(t, on=["key", "year"]); s = s[(s.before > 20_000) & (s.price / s.before).between(.3, 12)].sample(min(n, len(s)), random_state=1).reset_index(drop=True); s["lb"] = np.log(s.before); s["gap"] = s.year - s.when
        s["t"] = pd.factorize(s.ptype.astype(str))[0]; s["new"], s["lease"] = s.is_new.astype(float), s.leasehold.astype(float); cols = [c for c in s.columns if c not in ("key", "uprn", "price", "ptype", "is_new", "leasehold", "postcode", "before")]; B = s[cols].to_numpy(np.float32); y = np.log(s.price.to_numpy(float)) - (s.lb.to_numpy() if what == "again" else 0); Z = vectors(d, s.uprn.to_numpy()); P = shuffle(Z, pd.factorize(s.postcode.str.split(" ").str[0])[0]); c, fold = folds(s); par = dict(objective="l2", learning_rate=.1, num_leaves=127, min_data_in_leaf=200, feature_fraction=.5, bagging_fraction=.7, bagging_freq=1, verbose=-1, seed=7, num_threads=T, max_bin=127); o = np.zeros(len(y))
        for k in range(4): o[fold == k] = lgb.train(par, lgb.Dataset(B[fold != k], y[fold != k]), 250).predict(B[fold == k])
        e = np.clip(y - o, -.6, .6); small = dict(par, learning_rate=.03, num_leaves=15, min_data_in_leaf=1500, feature_fraction=.3, lambda_l2=50); E = {"facts we hold": np.abs(y - o)}
        for nme, V in (("own view", Z), ("another home's view", P)):
            q = np.zeros(len(y))
            for k in range(4): q[fold == k] = lgb.train(small, lgb.Dataset(V[fold != k], e[fold != k]), 150).predict(V[fold == k])
            E[nme] = np.abs(y - o - q)
        ub, inv = np.unique(c, return_inverse=True); cn = np.bincount(inv); W = np.random.default_rng(1).poisson(1., (500, len(ub))).astype(float); m = {k: np.bincount(inv, v) for k, v in E.items()}; r = {k: round(float(v.mean()), 5) for k, v in E.items()}
        for a, b in (("own view", "facts we hold"), ("another home's view", "facts we hold"), ("own view", "another home's view")): d_ = (W @ (m[a] - m[b])) / (W @ cn); r[f"{a} less {b}"] = [round(float((m[a] - m[b]).sum() / cn.sum()), 5)] + [round(float(v), 5) for v in np.percentile(d_, [2.5, 97.5])]
        res[what] = r; say(what, json.dumps(r)); (OUT / "SCENE_FOCUS.json").write_text(json.dumps(res, indent=1))


def timing(d):
    import local_eval as LE
    import match_test as MT
    import screen_catb as SC
    import screen_late as SL
    import stack_late as ST
    t = LE.load_test(SL.PANEL); keep = t["year"] <= 2018; ym = SL.end_ym()[keep]; tk = {k: v[keep] for k, v in t.items()}; year = tk["year"].astype("int64"); start = year * 12; rows = SC.test_rows()[keep]
    pc = pq.read_table("research/data/transactions.parquet", columns=["postcode"]).column(0).combine_chunks(); pc = pc.take(__import__("pyarrow").array(rows)).to_pandas().astype(str).to_numpy(); Z = vectors(d, np.load(d + "/timing_uprn.npy")); own = np.isfinite(Z[:, 0]); q = pd.read_parquet(SIG.format("scene")).set_index("postcode").reindex(pc).to_numpy(np.float32); Z[~own] = q[~own]; del q
    say("homes", len(Z), "own view", round(float(own.mean()), 3), "own or postcode's", round(float(np.isfinite(Z[:, 0]).mean()), 3)); P = shuffle(Z, pd.factorize(pd.Series(pc).str.split(" ").str[0])[0])
    p = np.load(SL.LAB / "preds" / f"{SL.CUR}@100.npy")[keep]; cert = np.vstack([np.load(SL.PANEL / f"R_EPC_{c}.npy")[np.load(SL.PANEL / f"year_{c}.npy") >= 2017] for c in (0, 1)]).astype("float32")[keep]
    later = ((ym >= start + 6) & (ym < start + 18)).astype(float); far = ((ym >= start + 9) & (ym < start + 18)).astype(float); early = ((ym >= start) & (ym < start + 6)).astype(float); base = np.column_stack([ST.logit(p), tk["tenure"].astype(float), cert]).astype(np.float32); S = {}; SETS = {"none": None, "first ten": Z[:, :10], "view": Z, "placebo": P}
    for n, c in SETS.items():
        X = np.column_stack([base, c]) if c is not None else base
        for s in MT.SEEDS[:2] if len(MT.SEEDS) > 2 else MT.SEEDS:
            o = np.empty(len(later)); par = {**ST.PAR, "objective": "binary", "seed": s, "num_threads": T}
            for a, b in ((2017, 2018), (2018, 2017)): m = lgb.train(par, lgb.Dataset(X[year == a], later[year == a], init_score=base[year == a, 0].astype(float)), ST.ROUNDS); o[year == b] = base[year == b, 0] + m.predict(X[year == b], raw_score=True)
            S[n, s] = o
        say(n, "scored")
    MT.SEEDS = tuple(sorted({s for _, s in S})); MT.SETS, MT.PAIRS = tuple(SETS), [("first ten", "none"), ("view", "none"), ("placebo", "none"), ("view", "placebo")]; MT.SHARED["a"] = (tk, S, later, far, early); R = dict(homes=len(later), later_sellers=int(later.sum()), bands={})
    with get_context("fork").Pool(2) as pool:
        for name, r in pool.imap(MT.band, LE.TENURE): R["bands"][name] = r; say(name, json.dumps(r["later"]))
    (OUT / "SCENE_LATE.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    {"price": price, "again": again, "timing": timing, "focus": focus}[sys.argv[1]](*sys.argv[2:3])
