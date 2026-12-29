"""Train times between every pair of stations until we hold the national timetable.

The government published how long it took from every neighbourhood in England to 79 large stations by public transport in the
2015 morning peak (JTS0925). Taking off the walk to a station close by leaves the train time from that station to each of the
79. Two stations' times to the same 79 places then pin down the time between them: it can be no shorter than the difference
of their times to any one place, nor longer than changing there. A model learns where between the two the truth lies.

  python research/src/rail_stopgap.py research/data/travel/obs_pt.npz research/data/travel/stations79.json   -> research/data/travel/rail.npz  (minutes, station x station)"""
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

D = "research/data/travel/"; WALK = 1.3 / 80                   # minutes to walk a metre of straight line
CATCH = 5                                                      # minutes the official times allow for catching the first service


def features(R, kmh, I, J, xs, drop=None):
    """What is known about each pair (I, J) without using hub `drop`."""
    a, b = R[I], R[J]
    if drop is not None: a, b = a.copy(), b.copy(); a[np.arange(len(I)), drop] = np.nan; b[np.arange(len(J)), drop] = np.nan
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore"); lo, hi = np.nanmax(np.abs(a - b), 1), np.nanmin(a + b, 1); hi2 = np.nanquantile(a + b, .1, axis=1)
    km = np.hypot(*(xs[I] - xs[J]).T) / 1000; return np.column_stack([km, lo, hi, hi2, kmh[I] + kmh[J], np.minimum(kmh[I], kmh[J]), np.isfinite(a + b).sum(1)])


def main(obs, hubs):
    t = time.time(); o = np.load(obs); q = json.load(open(hubs)); st = [s for s in json.load(open("research/outputs/site5/stations.json")) if s[3] == 1]; G = Transformer.from_crs(4326, 27700, always_xy=True)
    xs = np.column_stack(G.transform([s[2] for s in st], [s[1] for s in st])); hx = np.column_stack(G.transform([s[2] for s in q], [s[1] for s in q])); H = cKDTree(xs).query(hx)[1]
    g = pd.read_parquet("research/data/geo_postcode.parquet", columns=["lsoa", "lon", "lat"]).groupby("lsoa").median().reindex(o["ls"]); ok = g.lon.notna().to_numpy(); P = np.column_stack(G.transform(g.lon[ok].to_numpy(), g.lat[ok].to_numpy())); A = o["A"][ok]
    R = np.full((len(st), len(q)), np.nan, "float32"); tree = cKDTree(P)
    for i, L in enumerate(tree.query_ball_point(xs, 1300)):
        if not L: d, L = tree.query(xs[i], 2); L = [j for j, k in zip(L, d) if k < 2500]
        if L:
            w = np.hypot(*(P[L] - xs[i]).T) * WALK; v = A[L] - w[:, None] - CATCH
            with np.errstate(all="ignore"): R[i] = np.nanquantile(v, .1, axis=0) if len(L) > 1 else v[0]
    R[H, np.arange(len(q))] = 0; R = np.where(R < 2, 2, R); km = np.hypot(xs[:, None, 0] - hx[None, :, 0], xs[:, None, 1] - hx[None, :, 1]) / 1000; walk = km * 1000 * WALK; R = np.where(R >= walk * .97, np.nan, R)      # quicker on foot: says nothing about trains
    print(f"{len(st):,} stations, {np.isfinite(R).any(1).mean():.0%} with real times to a hub, {np.isfinite(R).sum():,} pairs ({time.time() - t:.0f} s)"); print("minutes from Bath Spa:", {s[3]: int(v) for s, v in zip(q, R[[s[0] for s in st].index("Bath Spa")]) if np.isfinite(v)})
    with np.errstate(all="ignore"): speed = np.where((km > 15) & (km < 120), km / R * 60, np.nan); kmh = np.nanmedian(speed, 1)
    I, J = np.nonzero(np.isfinite(R) & (km > 2)); y = R[I, J]; X = features(R, kmh, I, H[J], xs, drop=J); rng = np.random.default_rng(1)
    blank = rng.random(len(X)) < .12; X[blank, 1:] = np.nan; base = np.column_stack([X[:, 0], 5 + X[:, 0] * 1.15 / 65 * 60]); part = rng.permutation(len(q)) % 4; pred = np.zeros(len(y)); par = dict(objective="l2", learning_rate=.07, num_leaves=31, min_data_in_leaf=200, monotone_constraints=[1, 1, 1, 1, 0, 0, 0], num_threads=2, verbose=-1)
    for f in range(4): m = lgb.train(par, lgb.Dataset(X[part[J] != f], y[part[J] != f]), 250); pred[part[J] == f] = m.predict(X[part[J] == f])
    for name, k in (("stations with real times", ~blank), ("stations without", blank)):
        e = np.abs(pred - y)[k]; b = np.abs(base[:, 1] - y)[k]; print(f"hubs kept back, {name}: typical miss {np.median(e):.1f} min ({np.median(e / y[k]):.0%}); the 65 km an hour rule {np.median(b):.1f} min ({np.median(b / y[k]):.0%})")
    m = lgb.train(par, lgb.Dataset(X, y), 250); n = len(st); T = np.full((n, n), np.inf, "float32"); allkm = np.hypot(xs[:, None, 0] - xs[None, :, 0], xs[:, None, 1] - xs[None, :, 1]) / 1000
    I, J = np.nonzero(np.triu(allkm < 330, 1))
    for c in np.array_split(np.arange(len(I)), 24): T[I[c], J[c]] = np.maximum(m.predict(features(R, kmh, I[c], J[c], xs), num_threads=4), 2)
    T = np.minimum(T, T.T); np.fill_diagonal(T, 0); T[:, H] = np.where(np.isfinite(R), R, T[:, H]); T[H] = T[:, H].T; T = np.minimum(T, T.T)
    ix = {s[0]: i for i, s in enumerate(st)}
    for a, b in (("Bath Spa", "London Paddington"), ("York", "London Kings Cross"), ("Bath Spa", "Bristol Temple Meads"), ("Bath Spa", "Chippenham"), ("Swindon", "London Paddington"), ("Frome", "Bath Spa"), ("Cardiff Central", "Bristol Temple Meads"), ("Sevenoaks", "London Charing Cross"), ("Macclesfield", "Manchester Piccadilly"), ("Trowbridge", "Bath Spa")):
        if a in ix and b in ix: print(f"  {a} to {b}: {T[ix[a], ix[b]]:.0f} min")
    np.savez(D + "rail.npz", T=T, name=np.array([s[0] for s in st]), lat=np.array([s[1] for s in st]), lon=np.array([s[2] for s in st])); print(f"done ({time.time() - t:.0f} s)")


if __name__ == "__main__":
    main(*sys.argv[1:])
