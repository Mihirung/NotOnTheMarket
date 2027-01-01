"""Do our measures of a home's surroundings follow what people find beautiful?

ScenicOrNot (Data Science Lab, Warwick Business School; Open Database Licence on its own site, non-commercial on an older page:
research use only until that is settled) holds ratings from 1 to 10 of one Geograph photo in most square kilometres of Great Britain.
Each photo in England and Wales with homes within 150 m is matched to the (up to) five nearest, and their measures are averaged.
The score belongs to the photo, not to the home: a photo may look the other way, so a link here is a floor, not the full strength.
Judged on 50 km squares the fit has not seen. Nothing here is home by home in the output.

Usage: python scenic_check.py <votes.tsv> <work folder>
"""
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pyproj import Transformer
from scipy.spatial import cKDTree

import like_this_house as L
import national_views as N
import views2 as V

OUT = Path("research/outputs/signals/SCENIC_CHECK.json")
NEAR, K = 150, 5
E0, N1, RES, B = 40000, 700000, 30., L.B
RAD = np.radians(B)
PLAIN = ["u_open", "u_long", "u_longest_km", "u_water", "u_tidal", "u_hills", "u_overlooked", "plot_open", "lm_n", "ground"]
SHAPE = ["across_near", "across_far", "open_sea", "shores", "framed", "layers", "rise_beyond", "skyline"]
PLACE = ["stands_above", "hill_behind", "relief", "water_3km", "trees_eye", "roofs_eye"]
CROWD = ["homes_300", "homes_1km"]


def runs(m):
    k = np.array([np.roll(r, -int(np.argmin(r))) for r in m]); d = np.diff(np.c_[np.zeros(len(m), int), k.astype(int), np.zeros(len(m), int)], axis=1)
    out = np.zeros(len(m))
    for i, r in enumerate(d):
        s, e = np.flatnonzero(r == 1), np.flatnonzero(r == -1); out[i] = ((e - s) >= 2).sum()
    return out


def shape(P, i):
    a = V.decode_angles(P["pu_a"][i]).astype(float); c = P["pu_c"][i]; w = P["pu_w"][i]; hi = np.where(w[:, 1] == 255, np.nan, V.decode_angles(w[:, 1])); wet = np.isfinite(hi)
    run = np.maximum.accumulate(a, 1); new = np.concatenate([np.ones_like(run[:, :1], bool), (run[:, 1:] - run[:, :-1]) > .06], 1); top = run[:, -1]
    over = lambda b: wet & new[:, b] & (a[:, b] > np.nan_to_num(hi, nan=99.) + .1)
    near = over(4) | over(5); far = over(6) & ~near; sea = wet & (np.nan_to_num(hi, nan=-99.) >= top - .12)
    mid = np.degrees(np.arctan2((wet * np.sin(RAD)).sum(1), (wet * np.cos(RAD)).sum(1))); t = (B[None] - mid[:, None] + 180) % 360 - 180; left = t < 0
    eye = np.zeros_like(wet); tree = np.zeros_like(wet)
    for b in (0, 1, 2):
        tops = (a[:, b] > -2) & (a[:, b] >= run[:, b] - .01); eye |= (c[:, b] == V.BUILDING) & tops; tree |= (c[:, b] == V.TREE) & tops
    sky = np.maximum(top, 0)
    return pd.DataFrame(dict(across_near=near.mean(1), across_far=far.mean(1), open_sea=sea.mean(1), shores=runs(near), framed=np.minimum((near & left).sum(1), (near & ~left).sum(1)) / 120,
                             layers=new[:, 2:].sum(1).mean(1), rise_beyond=np.where(near, top - np.nan_to_num(hi), 0).sum(1) / np.maximum(near.sum(1), 1), skyline=sky.std(1),
                             roofs_eye=eye.mean(1), trees_eye=tree.mean(1)))


def land(x, y, face):
    z = np.load("research/data/far30/far30_z.npy", mmap_mode="r"); wb = np.load("research/data/far30/far30_wb.npy", mmap_mode="r"); m = 100
    yy, xx = np.mgrid[-m:m + 1, -m:m + 1]; d = np.hypot(xx, yy) * RES; br = np.degrees(np.arctan2(xx, -yy)) % 360; r500 = (d < 500) & (d > 60); near = d < 3000; r1 = d < 1000; out = []
    for px, py, f in zip(x, y, face):
        ci, ri = int((px - E0) / RES), int((N1 - py) / RES); Z = np.asarray(z[ri - m:ri + m + 1, ci - m:ci + m + 1]) / 10.; W = np.asarray(wb[ri - m:ri + m + 1, ci - m:ci + m + 1]) > 0
        if Z.shape != d.shape: out.append([np.nan] * 4); continue
        t = np.abs((br - f + 180) % 360 - 180); g = float(np.median(Z[m - 1:m + 2, m - 1:m + 2])); out.append([g - Z[r500 & (t < 60)].mean(), np.percentile(Z[r500 & (t > 120)], 80) - g, Z[r1].std(), W[near].mean()])
    return pd.DataFrame(out, columns=["stands_above", "hill_behind", "relief", "water_3km"])


LIGHT = ["sun_energy", "cloud", "open_sky", "water_3km", "water_sides"]


def sky_one(job):
    cell, g = job; h = pq.read_table(Path(L.NAT) / "cells" / f"{cell}.parquet", columns=["x", "y", "u_horizon"]).to_pandas(); dd, j = cKDTree(h[["x", "y"]].to_numpy(float)).query(g[["e", "n"]].to_numpy(), k=K, distance_upper_bound=NEAR)
    return pd.Series(np.nanmean(np.where(np.isfinite(dd), h.u_horizon.to_numpy()[np.minimum(j, len(h) - 1)], np.nan), 1), index=g.index)


def sky(d):
    """How low the skyline sits round the nearest homes, upstairs (higher is more open)."""
    cell = (d.e // 10000).astype(int).astype(str) + "_" + (d.n // 10000).astype(int).astype(str)
    with get_context("fork").Pool(4) as pool: return -pd.concat(pool.imap_unordered(sky_one, list(d.groupby(cell)), chunksize=8)).reindex(d.index).to_numpy()


def light(d):
    """Sun through the year, cloud, how much sky is open, and water on how many sides (within 2 km) to throw light back."""
    z = np.load("research/data/climate/chelsa_gb.npz"); lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(d.e.to_numpy(), d.n.to_numpy()); out = {}
    for k, name in (("rsds", "sun_energy"), ("clt", "cloud")):
        t = z[k + "_transform"]; a = z[k].mean(0); out[name] = a[((lat - t[5]) / t[4]).astype(int).clip(0, a.shape[0] - 1), ((lon - t[2]) / t[0]).astype(int).clip(0, a.shape[1] - 1)]
    wb = np.load("research/data/far30/far30_wb.npy", mmap_mode="r"); b = np.radians(np.arange(0, 360, 10.)); r = np.arange(90, 2000, 60.); hit = np.zeros((len(d), 36), bool)
    for x in r: hit |= wb[((N1 - d.n.to_numpy()[:, None] - x * np.cos(b)) / RES).astype(int), ((d.e.to_numpy()[:, None] + x * np.sin(b) - E0) / RES).astype(int)] > 0
    out["water_sides"] = hit.mean(1); out["open_sky"] = sky(d); return pd.DataFrame(out, index=d.index)


def one(job):
    cell, g = job                                                # photos in this 10 km square
    f = Path(L.NAT) / "cells" / f"{cell}.parquet"
    if not f.exists() or not {"h3", *PLAIN} <= set(pq.read_schema(f).names): return None          # squares with no home placed
    h = pd.read_parquet(f, columns=["x", "y", "h3", "u_best_bearing"] + PLAIN).reset_index(drop=True)
    d, j = cKDTree(h[["x", "y"]].to_numpy(float)).query(g[["e", "n"]].to_numpy(), k=K, distance_upper_bound=NEAR); ok = np.isfinite(d[:, 0]); g, d, j = g[ok].reset_index(drop=True), d[ok], j[ok]
    if not len(g): return None
    u = np.unique(j[np.isfinite(d)]); q = h.loc[u].reset_index(drop=True); P = N.load_panos(L.NAT, N._cid(cell)); i = q.h3.to_numpy() if q.h3.max() < len(P["pu_a"]) else u
    q = pd.concat([q, shape(P, i), land(q.x, q.y, q.u_best_bearing.fillna(180))], axis=1); at = {v: k for k, v in enumerate(u)}; M = q[PLAIN + SHAPE + PLACE].to_numpy(float)
    V_ = np.array([np.nanmean(M[[at[v] for v, dd in zip(jj, dist) if np.isfinite(dd)]], 0) for jj, dist in zip(j, d)]); r = pd.DataFrame(V_, columns=PLAIN + SHAPE + PLACE); r["near_m"] = d[:, 0]
    return pd.concat([g, r], axis=1)


def halves(v, rng):
    a, b = [], []
    for s in v:
        x = rng.permutation(np.fromstring(s, sep=",")); k = len(x) // 2; a.append(x[:k].mean()); b.append(x[k:].mean())
    r = np.corrcoef(a, b)[0, 1]; return 2 * r / (1 + r)


def main(votes, work):
    import lightgbm as lgb
    work = Path(work); p = pd.read_csv(votes, sep="\t"); T = Transformer.from_crs(4326, 27700, always_xy=True); p["e"], p["n"] = T.transform(p.Lon.to_numpy(), p.Lat.to_numpy()); p = p[np.isfinite(p.e) & (p.n < 660000)]
    keep = work / "photos.parquet"
    if not keep.exists():
        p["cell"] = (p.e // 10000).astype(int).astype(str) + "_" + (p.n // 10000).astype(int).astype(str); jobs = [(c, g[["ID", "Average", "Votes", "e", "n"]]) for c, g in p.groupby("cell")]
        with get_context("fork").Pool(4) as pool: d = pd.concat([x for x in pool.imap_unordered(one, jobs, chunksize=4) if x is not None], ignore_index=True)
        xy = pq.read_table("research/data/ew_positions.parquet", columns=["x", "y"]).to_pandas().to_numpy(np.float32); tree = cKDTree(xy); e = d[["e", "n"]].to_numpy()
        d["homes_300"] = tree.query_ball_point(e, 300, return_length=True, workers=3); d["homes_1km"] = tree.query_ball_point(e, 1000, return_length=True, workers=3); d.to_parquet(keep); print(len(d), "photos matched"); return
    d = pd.read_parquet(keep).merge(pd.read_parquet(work / "extra.parquet"), on="ID"); d["built_100"] = d.built_100.clip(upper=1); y = d.Average.to_numpy(); d = pd.concat([d, light(d)], axis=1)
    d["block"] = (d.e // 50000).astype(int) * 100 + (d.n // 50000).astype(int); rng = np.random.default_rng(7); d["far_shore_near"] = -np.log(d.far_shore_m.fillna(60000.))
    res = dict(photos=len(d), homes_within_m=NEAR, mean=round(float(y.mean()), 2), reliability=round(float(halves(d.Votes, rng)), 3)); hi, lo = y >= np.quantile(y, .9), y <= np.quantile(y, .1); res["cut"] = [float(np.quantile(y, .9)), float(np.quantile(y, .1))]
    ry = pd.Series(y).rank(); band = pd.qcut(np.log1p(d.homes_300).rank(method="first"), 20, labels=False); rows = {}
    shp, plc = SHAPE + ["far_shore_near", "across_deg", "water_deg"], [c for c in PLACE if c != "water_3km"] + ["built_100"]
    for c in dict.fromkeys(PLAIN + shp + plc + CROWD + LIGHT + ["far_shore_m"]):
        v = d[c]; ok = v.notna().to_numpy(); r = v[ok].rank(); b, q = band[ok], ry[ok]
        rows[c] = dict(top=round(float(v[hi].mean()), 3), bottom=round(float(v[lo].mean()), 3), rank_corr=round(float(np.corrcoef(r, q)[0, 1]), 3), same_density=round(float(np.corrcoef(r - r.groupby(b).transform("mean"), q - q.groupby(b).transform("mean"))[0, 1]), 3))
    res["measures"] = rows; folds = d.block.map({b: k % 5 for k, b in enumerate(rng.permutation(d.block.unique()))}).to_numpy(); P, fits = {}, {}

    def oof(cols, t):
        o = np.zeros(len(d))
        for k in range(5):
            m = lgb.train(dict(objective="l2", learning_rate=.06, num_leaves=20, min_data_in_leaf=100, feature_fraction=.6, bagging_fraction=.8, bagging_freq=1, verbose=-1, seed=7, num_threads=4), lgb.Dataset(d.loc[folds != k, cols], t[folds != k]), 200); o[folds == k] = m.predict(d.loc[folds == k, cols])
        return o
    sets = dict(crowding=CROWD, plain_views=CROWD + PLAIN, plus_place=CROWD + PLAIN + plc, plus_shape=CROWD + PLAIN + plc + shp); sets["plus_light"] = sets["plus_shape"] + LIGHT; sets["light_only"] = LIGHT
    sets["six"] = ["across_deg", "far_shore_near", "built_100", "homes_300", "hill_behind", "water_3km"]; cap = np.sqrt(res["reliability"]); corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    for name, cols in sets.items(): P[name] = oof(cols, y); fits[name] = dict(corr=round(corr(P[name], y), 3), of_what_is_possible=round(corr(P[name], y) / cap, 3))
    bl = d.block.to_numpy(); ub = np.unique(bl); ix = {b: np.flatnonzero(bl == b) for b in ub}; draws = [np.concatenate([ix[k] for k in rng.choice(ub, len(ub))]) for _ in range(400)]
    for a, b in (("plain_views", "crowding"), ("plus_place", "plain_views"), ("plus_shape", "plus_place"), ("plus_light", "plus_shape")):
        fits[a]["gain"] = [round(corr(P[a], y) - corr(P[b], y), 3)] + [round(float(x), 3) for x in np.percentile([corr(P[a][s], y[s]) - corr(P[b][s], y[s]) for s in draws], [2.5, 97.5])]
    # light on its own, and what is left of it once the view and setting are held the same
    left = y - P["plus_shape"]; res["light"] = {}
    for c in LIGHT:
        v = d[c].fillna(d[c].median()).to_numpy(); u = v - oof(sets["plus_shape"], v); u = np.clip(u, *np.percentile(u, [1, 99])); res["light"][c] = dict(alone=round(corr(v, y), 3), view_held_the_same=[round(corr(u, left), 3)] + [round(float(x), 3) for x in np.percentile([corr(u[s], left[s]) for s in draws], [2.5, 97.5])])
    q = pd.qcut(pd.Series(P["plus_shape"]).rank(method="first"), 10, labels=False); res["fits"] = fits; res["people_by_our_tenth"] = [round(float(y[q == k].mean()), 2) for k in range(10)]; res["rated_7_plus_by_our_tenth"] = [round(float((y[q == k] >= 7).mean()), 3) for k in range(10)]
    w = d.water_deg.to_numpy() >= 30; res["with_water_in_view"] = dict(photos=int(w.sum()), **{c: round(float(np.corrcoef(d.loc[w, c].rank(), ry[w])[0, 1]), 3) for c in ("across_near", "across_deg", "far_shore_near", "framed", "shores", "open_sea", "rise_beyond", "layers", "skyline", "built_100", "homes_300", "hill_behind", "stands_above", "water_3km", "relief")})
    OUT.write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != "measures"})); print(pd.DataFrame(rows).T.sort_values("same_density", ascending=False).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:3])
