"""How fast each kind of road really is, learnt from the government's own journey times.

The Department for Transport published the morning-peak time by car from every neighbourhood in England (32,844 of them) to
79 named stations (table JTS0926, 2015). Each round finds the quickest route for a sample of those journeys on our network,
adds up the length of each kind of road along it, and finds the speeds that make the totals match. Half the stations and a
separate set of neighbourhoods are kept back to check the answer.

  python research/src/road_speeds.py obs_car.npz stations79.json (from jts_load.py)     -> research/data/travel/speeds.json, minutes.npy (per link)"""
import json
import sys
import time

import numba as nb
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from scipy.spatial import cKDTree

D = "research/data/travel/"
KIND = ["motorway, open", "motorway, built up", "trunk A, dual", "trunk A, single", "A dual, open", "A dual, built up", "A, open country", "A, village edge",
        "A, suburb", "A, town", "A, city", "A, inner city", "B or C, open country", "B or C, village edge", "B or C, suburb", "B or C, town", "lane, open country",
        "street, village", "street, town", "street, city", "private or restricted"]
PARKING = 5.0
START = [58, 45, 48, 38, 45, 22, 36, 28, 20, 15, 12, 9, 30, 25, 18, 13, 24, 20, 14, 11, 8]                   # mph, to begin with
LOW, HIGH = [40, 20, 28, 24, 24, 10, 25, 15, 10, 8, 5, 4, 20, 14, 9, 6, 14, 10, 7, 5, 4], [70, 65, 66, 52, 60, 40, 48, 42, 34, 28, 24, 20, 44, 38, 30, 24, 36, 30, 24, 20, 16]


def kinds(net, den):
    c, f, form, tr = net["cls"], net["func"], net["form"], net["trunk"]; dual = np.isin(form, [1, 2]); k = np.full(len(c), 20, "int8")
    st = np.isin(c, [4, 5, 6]) & ~np.isin(f, [6, 7]); k[st] = 16 + np.digitize(den[st], [100, 1000, 3000])
    bc = np.isin(c, [2, 3]); k[bc] = 12 + np.digitize(den[bc], [150, 1000, 2500])
    a = c == 1; k[a] = 6 + np.digitize(den[a], [150, 700, 1800, 3500, 6500]); d = a & dual; k[d] = 4 + (den[d] >= 700)
    t = a & tr; k[t] = 2 + ~dual[t]; m = c == 0; k[m] = (den[m] >= 700).astype(int)
    return k


@nb.njit(cache=True)
def csr(n, u, v):
    p = np.zeros(n + 1, np.int64)
    for i in range(len(u)):
        p[u[i] + 1] += 1; p[v[i] + 1] += 1
    p = np.cumsum(p); q = p.copy(); to = np.empty(2 * len(u), np.int32); ln = np.empty(2 * len(u), np.int32)
    for i in range(len(u)):
        a, b = u[i], v[i]; to[q[a]] = b; ln[q[a]] = i; q[a] += 1; to[q[b]] = a; ln[q[b]] = i; q[b] += 1
    return p, to, ln


@nb.njit(cache=True)
def dijkstra(p, to, ln, w, s, far):
    n = len(p) - 1; dist = np.full(n, np.inf, np.float32); via = np.full(n, -1, np.int32); hk = np.empty(1 << 20, np.float32); hv = np.empty(1 << 20, np.int32); m = 1
    dist[s] = 0; hk[0] = 0; hv[0] = s
    while m:
        k, x = hk[0], hv[0]; m -= 1; lk, lv = hk[m], hv[m]; i = 0
        while True:
            c = 2 * i + 1
            if c >= m: break
            if c + 1 < m and hk[c + 1] < hk[c]: c += 1
            if hk[c] >= lk: break
            hk[i] = hk[c]; hv[i] = hv[c]; i = c
        hk[i] = lk; hv[i] = lv
        if k > dist[x]: continue
        if k > far: break
        for j in range(p[x], p[x + 1]):
            y = to[j]; d = k + w[ln[j]]
            if d < dist[y]:
                dist[y] = d; via[y] = ln[j]
                if m >= len(hk):
                    hk = np.concatenate((hk, np.empty(len(hk), np.float32))); hv = np.concatenate((hv, np.empty(len(hv), np.int32)))
                i = m; m += 1
                while i:
                    q = (i - 1) // 2
                    if hk[q] <= d: break
                    hk[i] = hk[q]; hv[i] = hv[q]; i = q
                hk[i] = d; hv[i] = y
    return dist, via


@nb.njit(parallel=True, cache=True)
def paths(p, to, ln, w, u, v, length, kind, K, src, dst, far):
    """Minutes and km of each kind of road, from each src to each dst."""
    T = np.empty((len(src), len(dst)), np.float32); F = np.zeros((len(src), len(dst), K + 1), np.float32)
    for a in nb.prange(len(src)):
        dist, via = dijkstra(p, to, ln, w, src[a], far)
        for b in range(len(dst)):
            x = dst[b]; T[a, b] = dist[x]
            if not np.isfinite(dist[x]): continue
            while via[x] >= 0:
                e = via[x]; F[a, b, kind[e]] += length[e] / 1000; x = u[e] if v[e] == x else v[e]
                if p[x + 1] - p[x] > 2: F[a, b, K] += 1
    return T, F


def snap(net, xy, kind):
    """The nearest junction of ordinary roads (not a motorway or a private drive)."""
    good = np.zeros(len(net["xy"]), bool); o = (kind > 1) & (kind != 20) & (net["form"] != 3); good[net["u"][o]] = True; good[net["v"][o]] = True; g = np.flatnonzero(good)
    d, i = cKDTree(net["xy"][g]).query(xy); return g[i], d


def report(name, est, y):
    ok = np.isfinite(est) & np.isfinite(y); e, y = est[ok], y[ok]; r = e / y
    print(f"  {name}: {ok.sum():,} journeys; typical miss {np.median(np.abs(e - y)):.1f} min ({np.median(np.abs(r - 1)):.1%}); over by {np.median(r) - 1:+.1%} in the middle; within 20% of the official time {np.mean(np.abs(r - 1) < .2):.0%}")


def main(obs, stations):
    from pyproj import Transformer
    t = time.time(); z = np.load(D + "net.npz"); net = {k: z[k] for k in z.files}; den = np.load(D + "link_density.npy"); kind = kinds(net, den); K = len(KIND); L = net["length"]
    P = csr(len(net["xy"]), net["u"], net["v"]); o = np.load(obs); to_grid = Transformer.from_crs(4326, 27700, always_xy=True)
    g = pd.read_parquet("research/data/geo_postcode.parquet", columns=["lsoa", "lon", "lat"]).groupby("lsoa").median().reindex(o["ls"]); has = g.lon.notna().to_numpy()
    x, y = to_grid.transform(g.lon.fillna(0).to_numpy(), g.lat.fillna(50).to_numpy()); home, off = snap(net, np.column_stack([x, y]), kind); has &= off < 1500
    q = json.load(open(stations)); sx, sy = to_grid.transform([s[2] for s in q], [s[1] for s in q]); src, soff = snap(net, np.column_stack([sx, sy]), kind); print("stations", len(q), "furthest from a road", int(soff.max()), "m")
    rng = np.random.default_rng(7); order = rng.permutation(np.flatnonzero(has)); fit, held = order[:5000], order[5000:8000]; A = o["A"].T
    st = rng.permutation(len(q)); sf, sh = st[: len(st) * 2 // 3], st[len(st) * 2 // 3:]
    lat, lon = g.lat.to_numpy(), g.lon.to_numpy(); km = np.array([np.hypot((lon - s[2]) * np.cos(np.radians(52.5)), lat - s[1]) * 111.2 for s in q]); r = km * 1.25
    old = 4 + (np.minimum(r, 3) / 22 + np.clip(r - 3, 0, 12) / 40 + np.maximum(r - 15, 0) / 70) * 60; near = (A <= 120) & (A >= 5)
    print("the formula used until now"); report("held-back places", np.where(near, old, np.nan)[np.ix_(sh, held)], A[np.ix_(sh, held)])
    pace = 60 / (np.array(START) * 1.609); junction, start = .03, 2.0; both = np.concatenate([fit, held])
    for step in range(6):
        w = (L / 1000 * pace[kind] + junction).astype("float32"); T, F = paths(P[0], P[1], P[2], w, net["u"], net["v"], L, kind, K, src, home[both], 200.0); est = T + start
        n = len(fit); Y = np.where(near, A, np.nan)[:, both]; print(f"round {step} ({time.time() - t:.0f} s)"); report("held-back places and stations", est[sh][:, n:], Y[sh][:, n:])
        if step == 5: break
        y, f = Y[sf][:, :n].ravel(), F[sf][:, :n].reshape(-1, K + 1); ok = np.isfinite(y) & (f.sum(1) > 0); y, f = y[ok], f[ok]; M = np.column_stack([f, np.ones(len(f))]); wt = 1 / np.sqrt(y); prior = np.concatenate([60 / (np.array(START) * 1.609), [.03, 2]]); scale = np.concatenate([prior[:K] * .3, [.03, 2]])
        pull = np.diag(1 / scale) * 12; lo, hi = np.concatenate([60 / (np.array(HIGH) * 1.609), [0, 0]]), np.concatenate([60 / (np.array(LOW) * 1.609), [.25, 6]])
        s = lsq_linear(np.vstack([M * wt[:, None], pull]), np.concatenate([y * wt, pull @ prior]), bounds=(lo, hi)).x; pace, junction, start = s[:K], s[K], s[K + 1]
    km_of = np.bincount(kind, L / 1000, K); print(pd.DataFrame({"mph": (60 / pace / 1.609).round(1), "km of road": km_of.round()}, index=KIND).to_string()); print(f"each junction {junction * 60:.1f} s, setting off and parking {start:.1f} min")
    start = max(start - PARKING, 1.0)                          # the official times allow this for parking: ours are the drive itself
    json.dump(dict(mph={k: round(60 / p / 1.609, 2) for k, p in zip(KIND, pace)}, junction_min=float(junction), start_min=float(start)), open(D + "speeds.json", "w"), indent=1); np.save(D + "minutes.npy", w)
    e, y = est[:, n:], Y[:, n:]; res = pd.DataFrame({"to": np.repeat([s[0] for s in q], e.shape[1]), "r": (e / y).ravel()}).dropna().groupby("to").r.median().round(2).sort_values(); print("by station, ours over official:", res.head(8).to_dict(), res.tail(8).to_dict()); np.savez(D + "check.npz", est=est, Y=Y, both=both)


if __name__ == "__main__":
    main(*sys.argv[1:])
