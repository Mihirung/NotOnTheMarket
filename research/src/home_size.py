"""How big each home on the map is, and how big a plot it stands on.

Floor area comes from the latest energy certificate and plot area from the Land Registry's outlines (plot_area.py), both
by property number. Where we know which property a home is (home_uprn.py) its own figures are used. Where we do not, but
home_place.py has narrowed it to a few properties whose sizes we know, the size is drawn from those, each counted by how
likely it is. Everywhere else both are estimated from the homes of its kind in its postcode and sector, from the property it most likely is (price_model.py
owners), and from what it is worth against its neighbours. The model learns from the homes whose property the Land Registry
itself has published, and is tested on postcode sectors it has not seen, twice over: as they are, and as if the home had no
certificate and no likely match, which is how a home not sold since 2008 looks to us.

A plot counts as a home's own only if it holds at most two address points: more is a block of flats, a farm or an estate
still in one title. Flats get no plot. Land a home owns under a second title is not counted.

Writes research/outputs/site5_cache/home_size.parquet, row for row with scored_all.parquet: m2 (floor area), plot (m2),
plot_hi (one home in five of this kind of estimate is bigger), m2_how and plot_how (0 not known, 1 the home's own, 2 estimated, 3 from the few properties it could be);
and research/outputs/lab/home_size.json, the test.

Usage: PYTHONPATH=research/src python research/src/home_size.py      (after home_place.py place, home_uprn.py and price_model.py price)
"""
import glob
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from home_place import KNOWN

CACHE = Path("research/outputs/site5_cache")
REPORT = Path("research/outputs/lab/home_size.json")
KIND = {"D": 0, "S": 1, "T": 2, "F": 3}
STATS = [f"{v}_{g}_{q}" for v in ("plot", "area") for g in ("pk", "sk") for q in ("20", "50", "80", "n")] + ["plot_p_20", "plot_p_50", "plot_p_80", "plot_p_n"]
FEATURES = STATS + ["kind", "now", "rel", "rel_sec", "tenure", "sure", "own_plot", "own_area"]
PAR = dict(learning_rate=.05, num_leaves=31, min_data_in_leaf=100, verbose=-1, num_threads=4, feature_fraction=.6)
ROUNDS = 400


def spread(code, v, name):
    """The 20th, 50th and 80th percentiles and the number in each group."""
    ok = np.isfinite(v) & (code >= 0); c, x = code[ok], v[ok]; o = np.lexsort((x, c)); c, x = c[o], x[o]
    st = np.flatnonzero(np.r_[True, c[1:] != c[:-1]]); n = np.diff(np.r_[st, len(c)]); out = {}
    for q in (20, 50, 80):
        k = (n - 1) * q / 100; lo = np.floor(k).astype(int); hi = np.minimum(lo + 1, n - 1); f = (k - lo).astype("float32"); out[f"{name}_{q}"] = x[st + lo] * (1 - f) + x[st + hi] * f
    return pd.DataFrame({**out, f"{name}_n": n.astype("float32")}, index=c[st]).astype("float32")


def without_itself(code, v, uprn, want_code, want_u, name):
    """The same for chosen homes, each with its own property left out."""
    ok = np.isfinite(v) & (code >= 0) & np.isin(code, want_code); c, x, u = code[ok], v[ok], uprn[ok]; o = np.argsort(c, kind="stable"); c, x, u = c[o], x[o], u[o]
    a, b = np.searchsorted(c, want_code), np.searchsorted(c, want_code, "right"); n = b - a; i = np.repeat(np.arange(len(want_code)), n); j = np.repeat(a, n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    keep = u[j] != want_u[i]; return spread(i[keep], x[j[keep]], name).reindex(np.arange(len(want_code)))


def properties():
    """Every property: its postcode, kind (from its certificate), log floor area and log plot."""
    t = pq.read_table("research/data/onsud/uprn_postcode.parquet"); u, col = t["uprn"].to_numpy(), t["postcode"].combine_chunks(); col = col if pa.types.is_dictionary(col.type) else col.dictionary_encode()
    names, code = col.dictionary.to_pylist(), col.indices.to_numpy(zero_copy_only=False).astype("int64"); o = np.argsort(u); u, code = u[o], code[o]; del t
    f = pq.read_table(CACHE / "floor.parquet", columns=["uprn", "area", "kind"]).to_pandas().drop_duplicates("uprn", keep="last")       # in order of property and month
    i = np.searchsorted(u, f.uprn.to_numpy()); area, kind = np.full(len(u), np.nan, "float32"), np.full(len(u), -1, "int8"); area[i], kind[i] = f.area.to_numpy(), f.kind.to_numpy(); del f
    p = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("research/data/plots/*.parquet"))], ignore_index=True); p = p[(p.n <= 2) & p.m2.between(20, 200_000)].sort_values("m2").drop_duplicates("uprn")
    i = np.minimum(np.searchsorted(u, p.uprn.to_numpy()), len(u) - 1); hit = u[i] == p.uprn.to_numpy(); plot = np.full(len(u), np.nan, "float32"); plot[i[hit]] = np.log(p.m2.to_numpy()[hit])
    return u, code, names, kind, area, plot


def measured(u):
    """The floor area and plot (m2) of chosen properties, by property number: for homes a planning record places."""
    want = pa.array(np.unique(u)); f = pq.read_table(CACHE / "floor.parquet", columns=["uprn", "area"], filters=pc.field("uprn").isin(want)).to_pandas().drop_duplicates("uprn", keep="last").set_index("uprn").area
    p = pd.concat([pq.read_table(f, filters=pc.field("uprn").isin(want)).to_pandas() for f in sorted(glob.glob("research/data/plots/*.parquet"))]); p = p[(p.n <= 2) & p.m2.between(20, 200_000)].sort_values("m2").drop_duplicates("uprn").set_index("uprn").m2
    return np.exp(f.reindex(u).to_numpy()), p.reindex(u).to_numpy()


def test(X, y, sector, use, name, small, upper=True):
    """Tested on sectors left out: the typical miss, and what a filter on the estimate would show."""
    f = pd.util.hash_array(sector.astype(object)) % 5; n = len(y); out, hi = np.zeros((2, n)), np.zeros((2, n)); rep = {}
    for k in range(5):
        a = use & (f != k); D = lgb.Dataset(np.concatenate([X[0][a], X[1][a]]), np.concatenate([y[a], y[a]]), free_raw_data=False); mid, up = lgb.train({**PAR, "objective": "l1"}, D, ROUNDS), lgb.train({**PAR, "objective": "quantile", "alpha": .8}, D, ROUNDS) if upper else None
        for s in (0, 1):
            out[s][f == k], hi[s][f == k] = mid.predict(X[s][f == k]), up.predict(X[s][f == k]) if upper else 0
    for s, lab in enumerate(("as_it_is", "nothing_known")):
        e = np.abs(np.exp(out[s] - y) - 1)[use]; r = {"homes": int(use.sum()), "typical_miss": round(float(np.median(e)), 4), "within_20": round(float(np.mean(e < .2)), 4), "within_33": round(float(np.mean(e < .33)), 4), "below_hi": round(float(np.mean(y[use] <= hi[s][use])), 4) if upper else None}
        for cut in small:
            T, P, H = (np.exp(v[use]) >= cut for v in (y, out[s], hi[s])); r[f"at_{cut}"] = {"true": round(float(T.mean()), 4), "right": round(float(T[P].mean()), 3) if P.any() else None, "found": round(float(P[T].mean()), 3), **({"right_hi": round(float(T[H].mean()), 3) if H.any() else None, "found_hi": round(float(H[T].mean()), 3)} if upper else {})}
        rep[lab] = r; print(name, lab, json.dumps(r), flush=True)
    D = lgb.Dataset(np.concatenate([X[0][use], X[1][use]]), np.concatenate([y[use], y[use]]), free_raw_data=False)
    return rep, lgb.train({**PAR, "objective": "l1"}, D, ROUNDS), lgb.train({**PAR, "objective": "quantile", "alpha": .8}, D, ROUNDS) if upper else None


def main():
    t0 = time.time(); say = lambda *a: print(f"{time.time() - t0:4.0f} s", *a, flush=True)
    U, code, names, kind, area, plot = properties(); say(f"{len(U):,} properties; floor area for {np.isfinite(area).mean():.1%}, a plot of its own for {np.isfinite(plot).mean():.1%}")
    s = pd.read_parquet(CACHE / "scored_all.parquet", columns=["ptype", "tenure", "p_sale", "postcode"]); own = pd.read_parquet(CACHE / "home_uprn.parquet", columns=["uprn", "how", "key"]); now = np.log(pq.read_table(CACHE / "price.parquet", columns=["price"])["price"].to_numpy().astype("float32"))
    assert len(s) == len(own) == len(now), "run home_uprn.py and price_model.py price again: the scores have changed"
    k = s.ptype.astype(str).map(KIND).fillna(-1).to_numpy("int64"); P = pd.Index(names).get_indexer(s.postcode.cat.categories)[s.postcode.cat.codes].astype("int64")
    sec_of = pd.factorize(pd.Series(names).str[:-2])[0].astype("int64"); S = np.where(P >= 0, sec_of[P], -1)
    pk, sk = np.where((P >= 0) & (k >= 0), P * 4 + k, -1), np.where((P >= 0) & (k >= 0), S * 4 + k, -1); upk, usk = np.where(kind >= 0, code * 4 + kind, -1), np.where(kind >= 0, sec_of[code] * 4 + kind, -1)
    rel = now - pd.Series(now).groupby(pk).transform("median").to_numpy(); rel_sec = now - pd.Series(now).groupby(sk).transform("median").to_numpy()
    G = [(upk, plot, "plot_pk", pk), (usk, plot, "plot_sk", sk), (upk, area, "area_pk", pk), (usk, area, "area_sk", sk), (code, plot, "plot_p", P)]; T = [(spread(c, v, n), h) for c, v, n, h in G]; say("typical sizes by postcode and sector")
    w = pq.read_table(CACHE / "own_floor.parquet", columns=["key", "u", "p"]).to_pandas().sort_values("p").drop_duplicates("key", keep="last").set_index("key"); top = s.p_sale.to_numpy() >= np.quantile(s.p_sale.to_numpy(), .7)

    def at(u, v):
        i = np.minimum(np.searchsorted(U, u), len(U) - 1); return np.where((u >= 0) & (U[i] == u), v[i], np.nan)

    def table(rows, stats=None):
        d = {} if stats is None else {c: stats[c].to_numpy() for c in stats}
        if stats is None:
            q = w.reindex(own.key.to_numpy()[rows]); u = q.u.fillna(-1).to_numpy("int64"); d.update(sure=q.p.to_numpy("float32"), own_plot=at(u, plot), own_area=at(u, area))
            for t, h in T:
                d.update({c: v.to_numpy() for c, v in t.reindex(h[rows]).items()})
        else:
            d.update(sure=np.nan, own_plot=np.nan, own_area=np.nan)
        d.update(kind=k[rows], now=now[rows], rel=rel[rows], rel_sec=rel_sec[rows], tenure=s.tenure.to_numpy()[rows]); return pd.DataFrame(d)[FEATURES].to_numpy("float32")

    r = np.flatnonzero((own.how.to_numpy() == 1) & (pk >= 0)); u = own.uprn.to_numpy()[r]; yp, ya = at(u, plot), at(u, area)
    left = pd.concat([t.reindex(h[r]).reset_index(drop=True) if n.endswith("sk") else without_itself(c, v, U, h[r], u, n) for (t, h), (c, v, n, _) in zip(T, G)], axis=1);      # one home hardly moves a sector
    X = [table(r), table(r, left)]; sector = np.asarray(names, object)[P[r]]; sector = pd.Series(sector).str[:-2].to_numpy(); say(f"{len(r):,} homes with an official answer")
    R = {}; R["plot"], pm, ph = test(X, np.nan_to_num(yp), sector, np.isfinite(yp) & (k[r] < 3), "plot", (500, 1000, 2000, 4000)); R["floor"], am, _ = test(X, np.nan_to_num(ya), sector, np.isfinite(ya), "floor", (100, 150, 200), upper=False); say("tested")

    N = len(s); m2, pl, hi = (np.zeros(N, "float32") for _ in range(3)); mh, ph_ = np.zeros(N, "int8"), np.zeros(N, "int8"); rows = np.flatnonzero(top & (pk >= 0))
    for a in range(0, len(rows), 500_000):
        i = rows[a:a + 500_000]; x = table(i); some = np.isfinite(x[:, [FEATURES.index("area_pk_50"), FEATURES.index("area_sk_50")]]).any(1); m2[i] = np.where(some, np.exp(am.predict(x)), 0); mh[i] = np.where(some, 2, 0)
        some = np.isfinite(x[:, [FEATURES.index("plot_p_50"), FEATURES.index("plot_sk_50")]]).any(1) & (k[i] < 3); pl[i] = np.where(some, np.exp(pm.predict(x)), 0); hi[i] = np.where(some, np.maximum(np.exp(ph.predict(x)), pl[i]), 0); ph_[i] = np.where(some, 2, 0)
    q = pd.read_parquet(CACHE / "home_place.parquet", columns=["key", "plot", "plot_hi", "area", "known_plot", "known_area"]).set_index("key"); q = q.reindex(own.key.to_numpy()[rows])      # the few properties each could be
    g = ((q.known_area >= KNOWN) & np.isfinite(q.area)).to_numpy(); m2[rows[g]], mh[rows[g]] = np.exp(q.area.to_numpy()[g]), 3
    g = ((q.known_plot >= KNOWN) & np.isfinite(q["plot"])).to_numpy() & (k[rows] < 3); pl[rows[g]], hi[rows[g]], ph_[rows[g]] = np.exp(q["plot"].to_numpy()[g]), np.exp(np.maximum(q.plot_hi, q["plot"]).to_numpy()[g]), 3; del q
    i = np.flatnonzero((own.how.to_numpy() > 0) & (k >= 0)); u = own.uprn.to_numpy()[i]; v = at(u, area); g = np.isfinite(v); m2[i[g]], mh[i[g]] = np.exp(v[g]), 1
    v = at(u, plot); g = np.isfinite(v) & (k[i] < 3); pl[i[g]] = hi[i[g]] = np.exp(v[g]); ph_[i[g]] = 1
    pd.DataFrame({"key": own.key, "m2": m2, "plot": pl, "plot_hi": hi, "m2_how": mh, "plot_how": ph_}).to_parquet(CACHE / "home_size.parquet", index=False)
    R["map"] = {"homes": int(len(rows)), "floor_own": int((mh[rows] == 1).sum()), "floor_of_a_few": int((mh[rows] == 3).sum()), "floor_estimated": int((mh[rows] == 2).sum()), "plot_own": int((ph_[rows] == 1).sum()), "plot_of_a_few": int((ph_[rows] == 3).sum()), "plot_estimated": int((ph_[rows] == 2).sum()), "houses": int((k[rows] < 3).sum()), "likely_match": round(float(w.p.reindex(own.key.to_numpy()[rows]).notna().mean()), 4), "councils": len(glob.glob("research/data/plots/*.parquet"))}
    json.dump(R, open(REPORT, "w"), indent=1); say(json.dumps(R["map"])); h = rows[k[rows] < 3]; print("floor m2", np.percentile(m2[rows][m2[rows] > 0], [5, 25, 50, 75, 95]).round().tolist(), "| plot m2", np.percentile(pl[h][pl[h] > 0], [5, 25, 50, 75, 95]).round().tolist())


if __name__ == "__main__":
    main()
