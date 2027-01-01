"""The grain of a place, and its planting, for every postcode: what is hard to put in a filter but easy to feel.

points    one standing point a postcode: the measured house nearest the middle of its homes             -> <dir>/points.parquet
grain     buildings and roads within 150 to 200 m, from OS OpenMap Local: how big and how mixed the buildings are, whether they line up or
          lie every way, how much ground they take, bends, dead ends, junctions, main roads; and the name of the street      -> <dir>/grain.parquet
planting  how green the ground stays, from a year of satellite pictures (flora.py)                      -> research/data/signals/planting_postcode.parquet
save      grain without the names                                                                       -> research/data/signals/grain_postcode.parquet

Usage: PYTHONPATH=research/src python research/src/grain.py <step> <dir>
Contains OS data (c) Crown copyright. (c) ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium, CC BY 4.0
"""
import glob
import sys
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely
from numba import njit

OS = Path("research/data/osmap/cells"); NAT = Path("research/outputs/national/cells"); SIG = Path("research/data/signals")
MAIN = {"Motorway", "Primary Road", "A Road", "B Road", "Motorway, Collapsed Dual Carriageway", "A Road, Collapsed Dual Carriageway", "B Road, Collapsed Dual Carriageway", "Primary Road, Collapsed Dual Carriageway"}
B150 = ["n_buildings", "size_mean", "size_sd", "built_share", "lined_up", "square_mean", "long_mean", "big_share", "near_size", "near_long", "gap"]
R200 = ["road_len", "main_len", "bends", "junctions", "dead_ends", "near_bend", "near_main"]
warnings.filterwarnings("ignore")


def points(d):
    fs = [f for f in sorted(NAT.glob("*.parquet")) if not f.stem.endswith("_sight") and {"postcode", "postcode_nearest", "eye_up"} <= set(pq.read_schema(f).names)]; L = []
    for f in fs:
        h = pq.read_table(f, columns=["x", "y", "uprn", "postcode", "postcode_nearest", "eye_up"]).to_pandas(); h["postcode"] = h.postcode.where(h.postcode.notna(), h.postcode_nearest); h = h[h.eye_up.notna() & h.postcode.notna()]; h["cell"] = f.stem; L.append(h[["x", "y", "uprn", "postcode", "cell"]])
    h = pd.concat(L, ignore_index=True); g = h.groupby("postcode", sort=False); h["d"] = (h.x - g.x.transform("mean")) ** 2 + (h.y - g.y.transform("mean")) ** 2; h = h.sort_values("d").drop_duplicates("postcode").drop(columns="d").sort_values(["cell", "postcode"]).reset_index(drop=True)
    h.to_parquet(Path(d) / "points.parquet"); print(len(h), "postcodes", flush=True)


@njit(cache=True)
def near_sum(px, py, bx, by, V, order, start, nx, ny, x0, y0, R, S):
    """For each point, sums over the things within R. V's columns are added up; also the nearest thing and its distance."""
    out = np.zeros((len(px), V.shape[1])); cnt = np.zeros(len(px)); who = np.full(len(px), -1); k = int(np.ceil(R / S))
    for i in range(len(px)):
        a, b = int((px[i] - x0) // S), int((py[i] - y0) // S); best = 1e18
        for u in range(max(0, a - k), min(nx, a + k + 1)):
            for v in range(max(0, b - k), min(ny, b + k + 1)):
                c = u * ny + v
                for q in range(start[c], start[c + 1]):
                    j = order[q]; dd = (bx[j] - px[i]) ** 2 + (by[j] - py[i]) ** 2
                    if dd < best: best = dd; who[i] = j
                    if dd <= R * R:
                        cnt[i] += 1
                        for m in range(V.shape[1]): out[i, m] += V[j, m]
    return out, cnt, who


def grid(px, py, bx, by, V, R, S=50.):
    x0, y0 = min(px.min(), bx.min()) - 1, min(py.min(), by.min()) - 1; nx, ny = int((max(px.max(), bx.max()) - x0) // S) + 1, int((max(py.max(), by.max()) - y0) // S) + 1
    c = ((bx - x0) // S).astype(np.int64) * ny + ((by - y0) // S).astype(np.int64); order = np.argsort(c, kind="stable"); start = np.searchsorted(c[order], np.arange(nx * ny + 1)); return near_sum(px, py, bx, by, V.astype(float), order, start, nx, ny, x0, y0, R, S)


def read(cell, name):
    fs = glob.glob(str(OS / cell / f"{name}_*.parquet")); return pd.concat([gpd.read_parquet(f) for f in fs]) if fs else None


def cell(job):
    c, p = job; px, py = p.x.to_numpy(float), p.y.to_numpy(float); o = pd.DataFrame({k: np.nan for k in B150 + R200}, index=p.index); o["street"] = None
    b = read(c, "Building")                                    # churches, schools and the like are in this layer too
    if b is not None:
        b = b.geometry.to_numpy(); b = b[~shapely.is_empty(b)]; A = shapely.area(b); b, A = b[A > 12], A[A > 12]
        if len(b):
            e = shapely.oriented_envelope(b); ok = shapely.get_type_id(e) == 3; b, A, e = b[ok], A[ok], e[ok]; k = shapely.get_coordinates(e).reshape(-1, 5, 2); s1, s2 = k[:, 1] - k[:, 0], k[:, 2] - k[:, 1]; l1, l2 = np.hypot(*s1.T), np.hypot(*s2.T)
            th = np.arctan2(s1[:, 1], s1[:, 0]); long = np.log(np.maximum(l1, l2) / np.maximum(np.minimum(l1, l2), 1)); sq = A / np.maximum(l1 * l2, 1); m = shapely.get_coordinates(shapely.centroid(b)); la = np.log(A); w = np.sqrt(A)
            V = np.column_stack([la, la ** 2, A, w * np.cos(4 * th), w * np.sin(4 * th), w, sq, long, A * (A > 800)]); S, n, who = grid(px, py, m[:, 0], m[:, 1], V, 150.); N = np.maximum(n, 1)
            o["n_buildings"] = np.log1p(n); o["size_mean"] = S[:, 0] / N; o["size_sd"] = np.sqrt(np.maximum(S[:, 1] / N - (S[:, 0] / N) ** 2, 0)); o["built_share"] = S[:, 2] / (np.pi * 150 ** 2); o["lined_up"] = np.hypot(S[:, 3], S[:, 4]) / np.maximum(S[:, 5], 1); o["square_mean"] = S[:, 6] / N; o["long_mean"] = S[:, 7] / N; o["big_share"] = S[:, 8] / np.maximum(S[:, 2], 1)
            g = who >= 0; o.loc[g, "near_size"] = la[who[g]]; o.loc[g, "near_long"] = long[who[g]]
            t = shapely.STRtree(b); i, d = t.query_nearest(b, exclusive=True, return_distance=True, all_matches=False) if len(b) > 1 else (np.zeros((2, 0), int), np.zeros(0)); gp = np.full(len(b), 50.); gp[i[0]] = np.minimum(d, 50); G, n2, _ = grid(px, py, m[:, 0], m[:, 1], gp[:, None], 150.); o["gap"] = np.log1p(G[:, 0] / np.maximum(n2, 1))
            o.loc[n == 0, ["size_mean", "size_sd", "lined_up", "square_mean", "long_mean", "big_share", "gap"]] = np.nan
    r = read(c, "Road")
    if r is not None and len(r):
        r = r.explode(index_parts=False); g = r.geometry.to_numpy(); L = shapely.length(g); ok = L > 1; r, g, L = r[ok], g[ok], L[ok]; main = r.CLASSIFICA.isin(MAIN).to_numpy(float); a, z = shapely.get_coordinates(shapely.get_point(g, 0)), shapely.get_coordinates(shapely.get_point(g, -1)); bend = np.log(L / np.maximum(np.hypot(*(a - z).T), L / 20))
        ends = np.round(np.vstack([a, z])).astype(np.int64); u, inv, k = np.unique(ends, axis=0, return_inverse=True, return_counts=True); edge = (np.abs(u % 10000 - 5000) > 4985).any(1)
        m = shapely.get_coordinates(shapely.line_interpolate_point(g, .5, normalized=True)); S, n, _ = grid(px, py, m[:, 0], m[:, 1], np.column_stack([L, L * main, L * bend]), 200.); o["road_len"] = np.log1p(S[:, 0]); o["main_len"] = np.log1p(S[:, 1]); o["bends"] = np.where(S[:, 0] > 0, S[:, 2] / np.maximum(S[:, 0], 1), np.nan)
        S, _, _ = grid(px, py, u[:, 0].astype(float), u[:, 1].astype(float), np.column_stack([k >= 3, (k == 1) & ~edge]).astype(float), 200.); o["junctions"] = np.log1p(S[:, 0]); o["dead_ends"] = np.log1p(S[:, 1])
        nm = r.DISTNAME.notna().to_numpy() & (r.DISTNAME.to_numpy() != "Unknown"); P = shapely.points(px, py); i, d = shapely.STRtree(g).query_nearest(P, return_distance=True, all_matches=False); o.iloc[i[0], o.columns.get_loc("near_bend")] = bend[i[1]]; o.iloc[i[0], o.columns.get_loc("near_main")] = main[i[1]]
        if nm.any():
            i, d = shapely.STRtree(g[nm]).query_nearest(P, return_distance=True, all_matches=False, max_distance=60); o.iloc[i[0], o.columns.get_loc("street")] = r.DISTNAME.to_numpy()[nm][i[1]]
    for q in B150 + R200: o[q] = o[q].astype("float32")
    return o


def grain(d):
    p = pd.read_parquet(Path(d) / "points.parquet"); jobs = [(c, g[["x", "y"]]) for c, g in p.groupby("cell")]; t = time.time(); L = []
    with get_context("fork").Pool(2) as pool:
        for n, o in enumerate(pool.imap_unordered(cell, jobs, chunksize=2)):
            L.append(o)
            if n % 150 == 0: print(n, "of", len(jobs), round(time.time() - t), "s", flush=True)
    o = pd.concat(L).reindex(p.index); pd.concat([p[["postcode", "x", "y", "uprn"]], o], axis=1).to_parquet(Path(d) / "grain.parquet"); print("finished", len(o), "named street", round(float(o.street.notna().mean()), 3), round(time.time() - t), "s", flush=True)


def save(d):
    g = pd.read_parquet(Path(d) / "grain.parquet").drop(columns=["x", "y", "uprn", "street"]); g.to_parquet(SIG / "grain_postcode.parquet", compression="zstd", index=False); print("saved", g.shape)


def planting(d):
    import flora as F
    p = pd.read_parquet(Path(d) / "points.parquet", columns=["postcode", "x", "y"]); from pyproj import Transformer
    p["lon"], p["lat"] = Transformer.from_crs(27700, 4326, always_xy=True).transform(p.x.to_numpy(), p.y.to_numpy()); S = F.SIDE; i, j = np.floor(p.lat).astype(int), np.floor(p.lon).astype(int); a, b = ((i + 1 - p.lat) * S).astype(int).clip(0, S - 1), ((p.lon - j) * S).astype(int).clip(0, S - 1); jobs = [(k, g[["lon", "lat"]]) for k, g in p.groupby([i, j, a, b])]; L = []; bad = []; t = time.time(); print(len(jobs), "parts", flush=True)
    with get_context("fork").Pool(2) as pool:
        for n, (w, m, r) in enumerate(pool.imap_unordered(F.part, jobs)):
            if r is None: bad.append((w, m)); continue
            for c in r: r[c] = np.clip(np.round(r[c] * (200 if c.split("_")[0] in ("ever", "fades", "green") else 1)), 0, 255).fillna(0).astype("uint8")
            L.append(r)
            if n % 30 == 0: print(n, round(time.time() - t), "s", flush=True)
    r = pd.concat(L).reindex(p.index); r.insert(0, "postcode", p.postcode); r.to_parquet(SIG / "planting_postcode.parquet", compression="zstd", index=False); print("finished", len(r), "missed", bad[:4], round(float(r.iloc[:, 1].notna().mean()), 4), round(time.time() - t), "s", flush=True)


if __name__ == "__main__":
    {"points": points, "grain": grain, "save": save, "planting": planting}[sys.argv[1]](sys.argv[2])
