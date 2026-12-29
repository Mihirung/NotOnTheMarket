"""Shrinks the road network to what a web page can carry, without changing any journey time by more than a rounding.

Every junction that is not on the short list below is taken out one at a time, and where the quickest way between two of its
neighbours ran through it, a direct link with the same time takes its place. What is left gives the same times between the
places kept: three points in every postcode sector (each standing for a third of its homes) and one junction in every
kilometre square where people live, so that any address has one close by.

  python research/src/road_core.py           research/data/travel/minutes.npy -> research/data/travel/core.npz
  python research/src/road_core.py check     its times against the full network's"""
import sys
import time

import numba as nb
import numpy as np
import pandas as pd
from road_speeds import D, csr, dijkstra, kinds, snap


@nb.njit(cache=True)
def push(hk, hv, m, d, y):
    i = m
    while i:
        q = (i - 1) // 2
        if hk[q] <= d: break
        hk[i] = hk[q]; hv[i] = hv[q]; i = q
    hk[i] = d; hv[i] = y
    return m + 1


@nb.njit(cache=True)
def pop(hk, hv, m):
    k, x = hk[0], hv[0]; m -= 1; lk, lv = hk[m], hv[m]; i = 0
    while True:
        c = 2 * i + 1
        if c >= m: break
        if c + 1 < m and hk[c + 1] < hk[c]: c += 1
        if hk[c] >= lk: break
        hk[i] = hk[c]; hv[i] = hv[c]; i = c
    hk[i] = lk; hv[i] = lv
    return k, x, m


@nb.njit(cache=True)
def link(head, nxt, to, wt, free, a, b, w):
    """Adds a-b on a's side, or shortens the one there."""
    e = head[a]
    while e >= 0:
        if to[e] == b:
            if w < wt[e]: wt[e] = w
            return free
        e = nxt[e]
    to[free] = b; wt[free] = w; nxt[free] = head[a]; head[a] = free
    return free + 1


@nb.njit(cache=True)
def tidy(head, nxt, to, gone, a):
    """Drops links to junctions already taken out; returns how many are left."""
    e, last, k = head[a], -1, 0
    while e >= 0:
        if gone[to[e]]:
            if last < 0: head[a] = nxt[e]
            else: nxt[last] = nxt[e]
        else:
            last = e; k += 1
        e = nxt[e]
    return k


@nb.njit(cache=True)
def around(head, nxt, to, wt, gone, x, N, W, dist, seen, dk, dv, settle, A, B, C):
    """The direct links that would be needed if junction x were taken out."""
    k = 0; e = head[x]
    while e >= 0: N[k] = to[e]; W[k] = wt[e]; k += 1; e = nxt[e]
    m = 0
    for i in range(k - 1):
        a = N[i]; far = W[i] + W[i + 1:k].max(); ns = 1; q = 0; dist[a] = 0; seen[0] = a; q = push(dk, dv, q, np.float32(0), a); done = 0
        while q and done < settle and q < 190_000 and ns < 190_000:
            d, y, q = pop(dk, dv, q)
            if d > dist[y]: continue
            if d > far: break
            done += 1; e = head[y]
            while e >= 0:
                z = to[e]
                if z != x and not gone[z]:
                    c = d + wt[e]
                    if c < dist[z] and c <= far:
                        if dist[z] == np.inf: seen[ns] = z; ns += 1
                        dist[z] = c; q = push(dk, dv, q, c, z)
                e = nxt[e]
        for j in range(i + 1, k):
            c = W[i] + W[j]
            if c < dist[N[j]] - 1e-5: A[m] = a; B[m] = N[j]; C[m] = c; m += 1
        for j in range(ns): dist[seen[j]] = np.inf
    return k, m


@nb.njit(cache=True)
def shrink(n, u, v, w, keep, settle):
    head = np.full(n, -1, np.int32); cap = 2 * len(u) * 2 + 60_000_000; nxt = np.empty(cap, np.int32); to = np.empty(cap, np.int32); wt = np.empty(cap, np.float32); free = 0
    for i in range(len(u)):
        free = link(head, nxt, to, wt, free, u[i], v[i], w[i]); free = link(head, nxt, to, wt, free, v[i], u[i], w[i])
    gone = np.zeros(n, np.bool_); depth = np.zeros(n, np.int32); hk = np.empty(n * 4 + 1000, np.float32); hv = np.empty(n * 4 + 1000, np.int32); m = 0
    for x in range(n):
        if not keep[x]: m = push(hk, hv, m, np.float32(tidy(head, nxt, to, gone, x)), x)
    dist = np.full(n, np.inf, np.float32); seen = np.empty(200_000, np.int32); dk = np.empty(200_000, np.float32); dv = np.empty(200_000, np.int32)
    N = np.empty(4000, np.int32); W = np.empty(4000, np.float32); A = np.empty(400_000, np.int32); B = np.empty(400_000, np.int32); C = np.empty(400_000, np.float32); left = m; big = 0
    while m:
        key, x, m = pop(hk, hv, m)
        if gone[x]: continue
        k = tidy(head, nxt, to, gone, x); add = 0
        if k > 1: k, add = around(head, nxt, to, wt, gone, x, N, W, dist, seen, dk, dv, settle if k < 8 else 4 * settle, A, B, C)
        else:
            if k == 1: N[0] = to[head[x]]
        now = np.float32(k) if k <= 2 else np.float32(2 + 2 * max(add - k, -2) + k + .5 * depth[x])       # what it would cost: links added less links removed, and how deep it sits
        if m and now > hk[0] + 1e-3 and now > key + 1e-3:
            m = push(hk, hv, m, now, x); continue
        left -= 1; big = max(big, k)
        if add > k + 1: continue                       # taking it out would make the file bigger, not smaller: it stays
        gone[x] = True
        for i in range(k): depth[N[i]] = max(depth[N[i]], depth[x] + 1)
        for i in range(add):
            free = link(head, nxt, to, wt, free, A[i], B[i], C[i]); free = link(head, nxt, to, wt, free, B[i], A[i], C[i])
        if left % 250_000 == 0 or (left < 250_000 and left % 50_000 == 0): print(left, "left to take out; the busiest had", big, "neighbours"); big = 0
        if free > cap - 100_000: return head, nxt, to, wt, gone, -1
    return head, nxt, to, wt, gone, free


@nb.njit(cache=True)
def listed(head, nxt, to, wt, gone, new):
    """The links left, once each, on the new numbering."""
    A = []; B = []; C = []
    for a in range(len(head)):
        if gone[a]: continue
        e = head[a]
        while e >= 0:
            if not gone[to[e]] and to[e] > a: A.append(new[a]); B.append(new[to[e]]); C.append(wt[e])
            e = nxt[e]
    return np.array(A, np.int32), np.array(B, np.int32), np.array(C, np.float32)


@nb.njit(parallel=True, cache=True)
def needed(p, to, ln, w, u, v, settle):
    """Which links are the quickest way between their two ends (another way round that is as quick makes a link unnecessary)."""
    n = len(p) - 1; ok = np.ones(len(u), np.bool_); parts = 256
    for c in nb.prange(parts):
        dist = np.full(n, np.inf, np.float32); seen = np.empty(200_000, np.int32); dk = np.empty(200_000, np.float32); dv = np.empty(200_000, np.int32)
        for a in range(n * c // parts, n * (c + 1) // parts):
            far = np.float32(0)
            for j in range(p[a], p[a + 1]):
                if to[j] > a: far = max(far, w[ln[j]])
            if far == 0: continue
            ns = 1; q = 0; dist[a] = 0; seen[0] = a; q = push(dk, dv, q, np.float32(0), a); done = 0
            while q and done < settle and ns < 190_000 and q < 190_000:
                d, y, q = pop(dk, dv, q)
                if d > dist[y]: continue
                if d > far: break
                done += 1
                for j in range(p[y], p[y + 1]):
                    z = to[j]; t = d + w[ln[j]]
                    if t < dist[z] and t <= far:
                        if dist[z] == np.inf: seen[ns] = z; ns += 1
                        dist[z] = t; q = push(dk, dv, q, t, z)
            for j in range(p[a], p[a + 1]):
                if to[j] > a and dist[to[j]] < w[ln[j]] - 1e-5: ok[ln[j]] = False
            for j in range(ns): dist[seen[j]] = np.inf
    return ok


# Car ferries: the road map stops at the water. Minutes are the crossing plus an ordinary wait or check-in: our own estimates.
FERRIES = [("Portsmouth to Fishbourne", 50.7985, -1.1080, 50.7315, -1.2115, 75), ("Lymington to Yarmouth", 50.7520, -1.5290, 50.7065, -1.4990, 70), ("Southampton to East Cowes", 50.8965, -1.4055, 50.7580, -1.2875, 95),
           ("Cowes to East Cowes", 50.7575, -1.2915, 50.7570, -1.2890, 13), ("Torpoint", 50.3760, -4.1870, 50.3755, -4.1930, 15), ("Sandbanks to Studland", 50.6830, -1.9490, 50.6790, -1.9515, 15),
           ("Dartmouth to Kingswear", 50.3590, -3.5760, 50.3580, -3.5710, 12), ("King Harry", 50.2165, -5.0290, 50.2160, -5.0245, 15), ("Woolwich", 51.4960, 0.0620, 51.4925, 0.0610, 20), ("Windermere", 54.3540, -2.9330, 54.3535, -2.9440, 25)]


def with_ferries(net, kind, w):
    """The network's links and times with the ferries added."""
    from pyproj import Transformer
    f = np.array([x[1:] for x in FERRIES], float); G = Transformer.from_crs(4326, 27700, always_xy=True); a, da = snap(net, np.column_stack(G.transform(f[:, 1], f[:, 0])), kind); b, db = snap(net, np.column_stack(G.transform(f[:, 3], f[:, 2])), kind)
    assert (a != b).all() and max(da.max(), db.max()) < 600, (da, db); return np.concatenate([net["u"], a]).astype("int32"), np.concatenate([net["v"], b]).astype("int32"), np.concatenate([w, f[:, 4]]).astype("float32")


def thirds(g):
    """Three points for each sector, each the middle one of a third of its postcodes: names, and sector x point x (east, north)."""
    N, P = [], []
    for s, t in g.groupby("sector"):
        q = t[["e", "n"]].to_numpy(); c = q - q.mean(0); ax = np.linalg.svd(c, full_matrices=False)[2][0] if len(q) > 2 else np.array([1., 0]); o = np.argsort(c @ ax, kind="stable"); N.append(s)
        P.append([q[k][np.argmin(((q[k] - np.median(q[k], 0)) ** 2).sum(1))] for k in (np.array_split(o, 3) if len(o) >= 3 else [o] * 3)])
    return np.array(N, "U8"), np.array(P)


def places(net, kind):
    """The junctions to keep: three for each sector, one for each kilometre square with homes."""
    from pyproj import Transformer
    g = pd.read_parquet("research/data/geo_postcode.parquet", columns=["postcode", "lon", "lat"]).dropna(); g = g[g.postcode.str.contains(" ")]
    e, n = Transformer.from_crs(4326, 27700, always_xy=True).transform(g.lon.to_numpy(), g.lat.to_numpy()); g["e"], g["n"] = e, n; g["sector"] = g.postcode.str[:-2]
    name, three = thirds(g); P = np.column_stack([np.repeat(name, 3).astype(object), three.reshape(-1, 2)])
    P = pd.DataFrame(P, columns=["sector", "e", "n"]).astype({"e": float, "n": float}); node, off = snap(net, P[["e", "n"]].to_numpy(), kind); P["node"] = node; P["off"] = off
    sq = g.groupby([g.e // 1000, g.n // 1000])[["e", "n"]].median(); cell, coff = snap(net, sq.to_numpy(), kind)
    print(f"{P.sector.nunique():,} sectors, {len(sq):,} squares with homes; a sector point is {np.median(off):.0f} m from its junction, at most {off.max():.0f} m"); return P, cell


def main():
    t = time.time(); z = np.load(D + "net.npz"); net = {k: z[k] for k in z.files}; kind = kinds(net, np.load(D + "link_density.npy")); w = np.load(D + "minutes.npy"); P, cell = places(net, kind); n = len(net["xy"]); keep = np.zeros(n, bool); keep[P.node] = True; keep[cell] = True; u, v, w = with_ferries(net, kind, w)
    print(f"keeping {keep.sum():,} of {n:,} junctions ({time.time() - t:.0f} s)", flush=True); R = shrink(n, u, v, w, keep, 40); assert R[5] > 0, "ran out of room"; print(f"shrunk ({time.time() - t:.0f} s)", flush=True)
    old = np.flatnonzero(~R[4]); new = np.full(n, -1, "int32"); new[old] = np.arange(len(old), dtype="int32"); a, b, c = listed(*R[:5], new); print(f"{len(old):,} junctions left, {len(a):,} links ({time.time() - t:.0f} s)", flush=True)
    ok = needed(*csr(len(old), a, b), c, a, b, 1500); a, b, c = a[ok], b[ok], c[ok]; print(f"{len(a):,} links needed ({time.time() - t:.0f} s)")
    np.savez(D + "core.npz", a=a, b=b, minutes=c, kept=keep[old], node=old, xy=net["xy"][old], sector=P.sector.to_numpy(dtype="U8"), at=new[P.node]); print("saved")


def check():
    z = np.load(D + "net.npz"); net = {k: z[k] for k in z.files}; u, v, w = with_ferries(net, kinds(net, np.load(D + "link_density.npy")), np.load(D + "minutes.npy")); full = csr(len(z["xy"]), u, v); c = np.load(D + "core.npz"); core = csr(len(c["node"]), c["a"], c["b"]); rng = np.random.default_rng(3); worst = []
    for s in rng.choice(len(c["node"]), 12, replace=False):
        d = dijkstra(*full, w, c["node"][s], 150.0)[0][c["node"]]; t = time.time(); e = dijkstra(*core, c["minutes"], s, 150.0)[0]; ms = (time.time() - t) * 1000; ok = d < 150; worst.append((np.abs(d - e)[ok].max(), np.abs(d - e)[ok].mean(), ok.sum(), ms))
    print("largest difference in minutes, average, places reached, milliseconds:"); print(np.round(worst, 3))


if __name__ == "__main__":
    check() if sys.argv[1:] == ["check"] else main()
