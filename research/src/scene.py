"""Every home's 360 degree view as a vector.

The national run keeps, for every home, what stands at each of seven distances (0 to 25 m, 80 m, 250 m, 800 m, 2.5 km, 8 km, 30 km) in 120 directions, from upstairs and
from the garden (national_house_view.py): the same scene the drawings show. Here each scene is turned so its main outlook is in the middle and its more open side is on the
right, boiled down to 24 directions by 13 facts (skyline, how much of each distance shows, buildings, trees, water, how broken the skyline is), and then to the few numbers
that hold most of the difference between one scene and another (principal components, learnt from 300,000 homes across the country).

fit                     learns the numbers                       -> outputs/national/scene_model.npz
run <want.npy> <out>    every home; averages by postcode        -> data/signals/scene_postcode.parquet; and each wanted home (sorted property numbers) -> <out>_x.npy, <out>_ok.npy

Usage: PYTHONPATH=research/src python research/src/scene.py fit|run ...
"""
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit, prange

import national_views as N
import views2 as V

NAT = Path("research/outputs/national"); MODEL = NAT / "scene_model.npz"; S, CH = 24, 13; UP, GA = 40, 16
LEVEL3 = int(V.encode_angles(np.array([3.]))[0])


@njit(fastmath=True)
def rays(a, c, w, t):
    """One scene, direction by direction: t (120, 12); gives how good an outlook each direction is."""
    g = np.zeros(120, np.float32)
    for r in range(120):
        top = 0; b = tr = nb = 0.
        for k in range(7):
            d = max(0, int(a[k, r]) - top); t[r, 1 + k] = d
            if k < 4 and d > 0:
                if c[k, r] == 2:
                    b += d
                    if k < 2: nb += d
                elif c[k, r] == 3: tr += d
            if a[k, r] > top: top = int(a[k, r])
            if k >= 3: g[r] += d * (k - 2)
        wt = float(w[1, r]) - float(w[0, r]) + 1. if w[0, r] < 255 else 0.
        t[r, 0] = top; t[r, 8] = b; t[r, 9] = tr; t[r, 10] = wt; t[r, 11] = nb; g[r] += 2 * wt - max(0., top - LEVEL3)
    return g


@njit(parallel=True, fastmath=True)
def scenes(a, c, w, a2, c2, w2):
    """Both scenes of each home, turned the same way round: (homes, 24 x 13) for upstairs and for the garden; and the way the main outlook faces (degrees)."""
    n = len(a); X = np.zeros((n, S * CH), np.float32); Y = np.zeros((n, S * CH), np.float32); face = np.zeros(n, np.float32)
    for i in prange(n):
        t = np.zeros((120, 12), np.float32); u = np.zeros((120, 12), np.float32); g = rays(a[i], c[i], w[i], t); rays(a2[i], c2[i], w2[i], u); best = -1e9; m = 0
        for r in range(120):
            q = 0.
            for j in range(-14, 15): q += g[(r + j) % 120] * (1 - abs(j) / 20.)
            if q > best: best = q; m = r
        L = R = 0.
        for j in range(8, 52): R += g[(m + j) % 120]; L += g[(m - j) % 120]
        s = 1 if R >= L else -1; face[i] = m * 3.
        for z, O in ((t, X), (u, Y)):
            for q in range(S):
                mu = sq = 0.
                for j in range(5):
                    r = (m + s * ((q - S // 2) * 5 + j)) % 120
                    for k in range(12): O[i, k * S + q] += z[r, k] / 5.
                    mu += z[r, 0] / 5.; sq += z[r, 0] ** 2 / 5.
                O[i, 12 * S + q] = np.sqrt(max(sq - mu * mu, 0.))
    return X, Y, face


def cells(): return [f for f in sorted((NAT / "cells").glob("*.parquet")) if not f.stem.endswith("_sight") and {"postcode", "postcode_nearest", "eye_up"} <= set(pq.read_schema(f).names)]


def load(f, pick=None):
    h = pq.read_table(f, columns=["uprn", "postcode", "postcode_nearest", "eye_up", "has_garden"]).to_pandas(); h["postcode"] = h.postcode.where(h.postcode.notna(), h.postcode_nearest); P = N.load_panos(NAT, N._cid(f.stem)); i = np.nonzero(h.eye_up.notna().to_numpy())[0]; i = i if pick is None else pick(i)
    X, Y, face = scenes(*(P[k][i] for k in ("pu_a", "pu_c", "pu_w", "pg_a", "pg_c", "pg_w"))); return h.iloc[i], X, Y, face


def learn(Z, n):
    """Each fact counts the same however large its numbers; then the directions in which scenes differ most."""
    mu = Z.mean(0); sd = np.repeat(np.sqrt(Z.reshape(len(Z), CH, S).var((0, 2)) + 1e-6), S); Z = (Z - mu) / sd; v, e = np.linalg.eigh(Z.T @ Z / len(Z)); o = np.argsort(-v); return mu, sd, e[:, o[:n]], v[o[:n]], float(v[o[:n]].sum() / v.sum())


def fit():
    rng = np.random.default_rng(4); fs = cells(); n = np.array([pq.ParquetFile(f).metadata.num_rows for f in fs]); keep = rng.choice(len(fs), 150, replace=False, p=n / n.sum()); A = []; B = []
    for k in keep:
        h, X, Y, _ = load(fs[k], lambda i: rng.permutation(i)[:2000]); A.append(X); B.append(Y[h.has_garden.to_numpy(bool)])
    u, g = learn(np.concatenate(A), UP), learn(np.concatenate(B), GA); np.savez(MODEL, umu=u[0], usd=u[1], ue=u[2], uv=u[3], gmu=g[0], gsd=g[1], ge=g[2], gv=g[3]); print("upstairs: share of the difference held", round(u[4], 3), "garden", round(g[4], 3), "first ten", (u[3][:10] / u[3].sum()).round(3), flush=True)


def project(m, X, Y, garden):
    """Whole numbers 0 to 255, 128 the national average, 32 one standard deviation."""
    A = ((X - m["umu"]) / m["usd"]) @ m["ue"] / np.sqrt(m["uv"]); B = ((Y - m["gmu"]) / m["gsd"]) @ m["ge"] / np.sqrt(m["gv"]); B[~garden] = 0; return np.hstack([A, B]).astype(np.float32)


code = lambda Z: np.clip(np.round(128 + 32 * Z), 0, 255).astype(np.uint8)


def one(f):
    h, X, Y, face = load(f); Z = project(M, X, Y, h.has_garden.to_numpy(bool)); pc, u = pd.factorize(h.postcode); ok = pc >= 0; G = np.zeros((len(u), Z.shape[1] + 1)); np.add.at(G, pc[ok], np.column_stack([Z[ok], np.ones(ok.sum())])); k = h.uprn.to_numpy("int64"); i = np.minimum(np.searchsorted(WANT, k), len(WANT) - 1); t = WANT[i] == k
    return list(u), G, i[t], code(Z[t]), (face[t] / 3).astype(np.uint8)


def run(want, out):
    global M, WANT
    M = dict(np.load(MODEL)); WANT = np.load(want); fs = cells(); t = time.time(); D = UP + GA; O = np.lib.format.open_memmap(out + "_x.npy", "w+", np.uint8, (len(WANT), D)); ok = np.zeros(len(WANT), np.uint8); F = np.zeros(len(WANT), np.uint8); names = []; G = []
    with get_context("fork").Pool(2) as pool:
        for n, (u, g, i, z, fc) in enumerate(pool.imap_unordered(one, fs, chunksize=1)):
            names += u; G.append(g); O[i] = z; ok[i] = 1; F[i] = fc
            if n % 100 == 0: print(n, "of", len(fs), round(time.time() - t), "s", flush=True)
    G = pd.DataFrame(np.concatenate(G)).groupby(np.array(names)).sum(); Z = G.iloc[:, :D].to_numpy() / G.iloc[:, [D]].to_numpy(); o = pd.DataFrame(code(Z), columns=[f"s{k}" for k in range(UP)] + [f"g{k}" for k in range(GA)]); o.insert(0, "postcode", G.index); o.to_parquet("research/data/signals/scene_postcode.parquet", compression="zstd", index=False)
    np.save(out + "_ok.npy", ok); np.save(out + "_face.npy", F); print("finished", len(o), "postcodes; wanted homes found", round(float(ok.mean()), 3), round(time.time() - t), "s", flush=True)


if __name__ == "__main__":
    {"fit": fit, "run": run}[sys.argv[1]](*sys.argv[2:])
