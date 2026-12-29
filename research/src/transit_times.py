"""Morning journey times by public transport, from every postcode sector to every other and to every rail station.

  python research/src/transit_times.py            the morning_*.npz files (transit_load.py) and rail.npz -> research/data/travel/pt.npz

Works backwards from each destination: for arrival times every 10 minutes from 7:00 to 10:00, the latest anyone could leave each stop
and still get there, walking to the first stop, between stops and from the last one. The rules are the government's own for
its journey time statistics: 5 minutes to catch the first service and 5 for each change, walks of up to 2 km at 4.8 km an
hour, stops within 150 m taken as one. A sector's time is the average of three points that each stand for a third of its homes.
Trains come from rail.npz (rail_stopgap.py) until morning_rail.npz, made from the national timetable, is there."""
import glob
import os
import sys
import time

import numba as nb
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

D = "research/data/travel/"
PACE = 1.3 / 4800 * 3600                                       # seconds to walk a metre of straight line
REACH, LINK, TOGETHER = 1540, 385, 150                         # metres in a straight line: to the first and from the last stop (2 km of road); between stops; one stop
ARRIVE = np.arange(7 * 3600, 10 * 3600 + 1, 600).astype(np.int32); LONGEST = int(2.5 * 3600)      # any arrival from 7:00 to 10:00: the quickest counts
CHANGE = 300                                                   # seconds to catch the first service, and for each change
AROUND = 80_000                                                # metres: how far a bus journey of that length can matter
NONE = 65535


def join(files):
    """All the hops on one numbering of stops, in order of leaving."""
    from pyproj import Transformer
    Z = [np.load(f) for f in files]; S = pd.concat([pd.DataFrame({"stop": z["stop"], "lat": z["lat"], "lon": z["lon"]}) for z in Z]).drop_duplicates("stop").reset_index(drop=True); ix = pd.Index(S.stop); C, base = [], 0
    for z in Z:
        m = ix.get_indexer(z["stop"]).astype("int32"); C.append(pd.DataFrame({"a": m[z["a"]], "b": m[z["b"]], "dep": z["dep"], "arr": z["arr"], "trip": z["trip"].astype("int32") + base, "up": z["up"], "dn": z["dn"]})); base += len(z["kind"])
    C = pd.concat(C, ignore_index=True); t = C.trip.to_numpy(); start = np.flatnonzero(np.r_[True, t[1:] != t[:-1]]); size = np.diff(np.r_[start, len(t)]); T = pd.DataFrame({"a": C.a.to_numpy()[start], "b": C.b.to_numpy()[start], "d": C.dep.to_numpy()[start], "n": size, "z": C.b.to_numpy()[start + size - 1]})
    keep = np.repeat(~T.duplicated().to_numpy(), size); print(f"{keep.sum():,} hops, {(~T.duplicated()).sum():,} services, {len(S):,} stops ({(~keep).sum():,} hops were in two files)", flush=True); C = C[keep]      # a bus over a regional border is in both files
    S["x"], S["y"] = Transformer.from_crs(4326, 27700, always_xy=True).transform(S.lon.to_numpy(), S.lat.to_numpy()); cell, first = pd.factorize(pd.MultiIndex.from_arrays([(S.x // TOGETHER).fillna(-1).astype(int), (S.y // TOGETHER).fillna(-1).astype(int)])); P = S.groupby(cell)[["x", "y"]].mean().to_numpy()
    C["a"], C["b"] = cell[C.a].astype("int32"), cell[C.b].astype("int32"); C = C[(C.a != C.b) & (C.arr >= C.dep)].sort_values(["dep", "arr"], kind="stable"); C["trip"] = pd.factorize(C.trip)[0].astype("int32"); return P, C.reset_index(drop=True)


def near(xy, P, reach):
    """Stops within reach of each point: where each point's list starts, the stops, and the seconds to walk there."""
    if not len(P): return np.zeros(len(xy) + 1, np.int64), np.empty(0, "int32"), np.empty(0, "int32")
    L = cKDTree(P).query_ball_point(xy, reach, workers=4); p = np.concatenate([[0], np.cumsum([len(i) for i in L])]).astype(np.int64); s = np.fromiter((j for i in L for j in i), "int32", p[-1]); o = np.repeat(np.arange(len(L)), np.diff(p)); return p, s, (np.hypot(*(P[s] - xy[o]).T) * PACE).astype("int32")


@nb.njit(cache=True)
def leave(a, b, dep, arr, trip, up, dn, hi, lp, ls, lw, ds, dw, by, S, stamp, tick):
    """The latest time to be at each stop and still arrive by `by`. S is filled in."""
    S[:] = -1
    for i in range(len(ds)): S[ds[i]] = max(S[ds[i]], by - dw[i])
    lowest = by - LONGEST
    for i in range(hi - 1, -1, -1):
        if dep[i] < lowest: break
        t = trip[i]; ok = stamp[t] == tick
        if not ok and dn[i] and arr[i] <= S[b[i]]: stamp[t] = tick; ok = True
        if ok and up[i]:
            v = dep[i] - CHANGE; x = a[i]
            if v > S[x]:
                S[x] = v
                for j in range(lp[x], lp[x + 1]):
                    w = v - lw[j]
                    if w > S[ls[j]]: S[ls[j]] = w


@nb.njit(parallel=True, cache=True)
def times(a, b, dep, arr, trip, up, dn, ends, nstop, ntrip, lp, ls, lw, dp, ds, dw, op, os_, ow, arrive, q):
    """Tenths of a minute from every home point (op) to every destination (dp): the q-th quickest of the arrival times."""
    n = len(op) - 1; m = len(dp) - 1; out = np.full((m, n), NONE, np.uint16)
    for d in nb.prange(m):
        S = np.empty(nstop, np.int32); stamp = np.full(ntrip, -1, np.int32); T = np.full((n, len(arrive)), np.int32(10**8), np.int32)
        for k in range(len(arrive)):
            leave(a, b, dep, arr, trip, up, dn, ends[k], lp, ls, lw, ds[dp[d]:dp[d + 1]], dw[dp[d]:dp[d + 1]], arrive[k], S, stamp, k)
            for o in range(n):
                best = -1
                for j in range(op[o], op[o + 1]):
                    v = S[os_[j]]
                    if v >= 0 and v - ow[j] > best: best = v - ow[j]
                if best > 0: T[o, k] = arrive[k] - best
        for o in range(n):
            v = np.sort(T[o])[q]
            if v < 10**7: out[d, o] = min(v // 6, NONE - 1)
    return out


def blocks(xy, size):
    """Points in groups of neighbours."""
    todo = [np.arange(len(xy))]
    while todo:
        i = todo.pop()
        if len(i) <= size: yield i; continue
        k = np.ptp(xy[i], axis=0).argmax(); o = i[np.argsort(xy[i, k], kind="stable")]; todo += [o[len(o) // 2:], o[:len(o) // 2]]


def run(P, C, dest, home, q=0, around=AROUND, size=260, say=True):
    """Tenths of a minute, destination x home point, by bus, tram and tube or on foot."""
    out = np.full((len(dest), len(home)), NONE, "uint16"); t = time.time(); done = 0; ca, cb = C.a.to_numpy(), C.b.to_numpy(); V = [C[k].to_numpy() for k in ("dep", "arr", "trip", "up", "dn")]
    for g in blocks(dest, size):
        lo, hi = dest[g].min(0) - around, dest[g].max(0) + around; inside = ((P > lo) & (P < hi)).all(1); hs = np.flatnonzero(((home > lo) & (home < hi)).all(1)); new = np.cumsum(inside) - 1; k = np.flatnonzero(inside[ca] & inside[cb]); done += len(g)
        if len(k) and len(hs):
            p = P[inside]; tr, uq = pd.factorize(V[2][k]); dep = V[0][k]; ends = np.searchsorted(dep, ARRIVE, side="right").astype(np.int64)
            out[np.ix_(g, hs)] = times(new[ca[k]].astype("int32"), new[cb[k]].astype("int32"), dep.astype("int32"), V[1][k].astype("int32"), tr.astype("int32"), V[3][k], V[4][k], ends, len(p), len(uq), *near(p, p, LINK), *near(dest[g], p, REACH), *near(home[hs], p, REACH), ARRIVE, q)
        if say: print(f"  {done:,} of {len(dest):,} ({time.time() - t:.0f} s)", flush=True)
    w = cKDTree(home).query_ball_point(dest, 7700)             # on foot, up to 10 km of road
    for d, L in enumerate(w): out[d, L] = np.minimum(out[d, L], (np.hypot(*(home[L] - dest[d]).T) * PACE / 6).astype("uint16"))
    return out


@nb.njit(parallel=True, cache=True)
def with_trains(B, access, egress_at, rail, most):
    """Adds the journeys with a train in the middle. B: destination x home; access: station x home; egress_at: destination x station."""
    nd, nh = B.shape; ns = access.shape[0]; near_s = np.full((nh, most), -1, np.int32)
    for h in nb.prange(nh):
        o = np.argsort(access[:, h])[:most]
        for i in range(most):
            if access[o[i], h] < 900: near_s[h, i] = o[i]
    out = B.copy()
    for d in nb.prange(nd):
        R = np.full(ns, np.int32(10**6), np.int32); o = np.argsort(egress_at[d])[:most]
        for t in o:
            e = np.int32(egress_at[d, t])
            if e >= 900: break
            for s in range(ns):
                if s != t and rail[s, t] + e < R[s]: R[s] = rail[s, t] + e
        for h in range(nh):
            for i in range(most):
                s = near_s[h, i]
                if s < 0: break
                v = access[s, h] + 50 + R[s]
                if v < out[d, h]: out[d, h] = v
    return out


def places():
    """Three points for each sector, and every rail station."""
    from pyproj import Transformer
    import road_core
    g = pd.read_parquet("research/data/geo_postcode.parquet", columns=["postcode", "lon", "lat"]).dropna(); g = g[g.postcode.str.contains(" ")]; G = Transformer.from_crs(4326, 27700, always_xy=True); g["e"], g["n"] = G.transform(g.lon.to_numpy(), g.lat.to_numpy()); g["sector"] = g.postcode.str[:-2]; name, three = road_core.thirds(g)
    r = np.load(D + "rail.npz"); return name, three, np.column_stack(G.transform(r["lon"], r["lat"])), r


def main():
    t = time.time(); files = sorted(glob.glob(D + "morning_*.npz")); real = any(f.endswith("rail.npz") for f in files); P, C = join(files); name, three, st, r = places(); home = np.concatenate([three.reshape(-1, 2), st]); dest = np.concatenate([three[:, 1], st]); n, ns = len(name), len(st)
    print(f"{n:,} sectors, {ns:,} stations, {len(P):,} stopping places, {len(C):,} hops; trains from {'the timetable' if real else 'rail_stopgap.py'} ({time.time() - t:.0f} s)", flush=True)
    B = run(P, C, dest, home, around=200_000 if real else AROUND, size=520); print(f"buses, trams and tube done ({time.time() - t:.0f} s)", flush=True)
    if not real: B = with_trains(B, B[n:], B[:, 3 * n:].copy(), np.minimum(r["T"] * 10, 10**6).astype("int32"), 24)
    H = B[:, :3 * n].reshape(len(dest), n, 3); T = np.where((H == NONE).any(2), 255, np.minimum(np.round(H.mean(2, dtype="float32") / 10), 255)).astype("uint8"); T[T > 180] = 255
    np.savez(D + "pt.npz", T=T, sector=name, x=dest[:, 0], y=dest[:, 1], real=real); print(f"saved: {(T < 255).mean():.1%} of pairs within three hours ({time.time() - t:.0f} s)")


if __name__ == "__main__":
    main()
