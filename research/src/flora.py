"""Planting seen from space: how green the ground stays in winter, how green it gets in summer, and how mixed it is, from a year of Sentinel-2 pictures.

ESA WorldCover 2021 gives, for every 10 m of ground, the greenness index (NDVI) that the year's pictures exceed 90%, 50% and 10% of the time. High all year is evergreen
(pine, holly, laurel, rhododendron, camellia) or winter grass; high then low is broadleaved wood or crops; a mix of both in a small space is a garden or parkland.

Usage: python flora.py <points .parquet with id, x, y and, if known, view_direction> <out .parquet>        points in British National Grid metres
(c) ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium, CC BY 4.0
"""
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
import rasterio
import scipy.ndimage as ndi
from pyproj import Transformer

URL = "/vsicurl/https://esa-worldcover-s2.s3.eu-central-1.amazonaws.com/ndvi/2021/{b}/ESA_WorldCover_10m_2021_v200_{t}_NDVI.tif"
ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="5", GDAL_CACHEMAX=134217728)
LEVEL, SIDE = 2, 4         # read at 20 m; quarter tiles at a time keep memory small


def part(job):
    """All the points in one quarter of a one-degree tile."""
    (i, j, a, b), d = job; t = f"N{i:02d}{'W' if j < 0 else 'E'}{abs(j):03d}"; pad = 120
    with rasterio.Env(**ENV):
        for k in range(3):
            try:
                with rasterio.open(URL.format(b=f"N{i:02d}", t=t)) as s:
                    n = s.width; q = n // SIDE; c0, r0 = max(b * q - pad * LEVEL, 0), max(a * q - pad * LEVEL, 0); c1, r1 = min((b + 1) * q + pad * LEVEL, n), min((a + 1) * q + pad * LEVEL, s.height); w = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0); shp = (3, (r1 - r0) // LEVEL, (c1 - c0) // LEVEL)
                    v = s.read(window=w, out_shape=shp).astype("float32"); px = LEVEL / n; break
            except rasterio.errors.RasterioIOError as e: err = str(e); time.sleep(4)
        else: return t, err[:80], None
    hi, mid, lo = v; ok = (hi > 0) | (mid > 0); lat = d.lat.to_numpy(); r = ((i + 1 - lat) / px - r0 / LEVEL); c = ((d.lon.to_numpy() - j) / px - c0 / LEVEL); m = 111_320 * px; kx = np.cos(np.radians(lat)); F = {}
    land = ok & (hi > 110); ever = land & (lo > 150); bare = land & (hi - lo > 90); O = ok.astype("float32"); L = land.astype("float32")          # index 0 to 250 stands for -0.25 to 1, near enough; only the order matters
    at = lambda g, rr, cc: ndi.map_coordinates(g, [rr - .5, cc - .5], order=1, mode="nearest"); kxm = float(kx.mean())
    for R in (60, 250, 1000):
        sz = (max(1, int(round(2 * R / m))), max(1, int(round(2 * R / (m * kxm))))); box = lambda g: ndi.uniform_filter(g.astype("float32"), sz); o = np.maximum(box(O), 1e-3); l = np.maximum(box(L), 1e-3)
        for nm, g in (("summer", hi), ("typical", mid), ("winter", lo)):
            F[f"{nm}_{R}"] = at(box(np.where(ok, g, 0)) / o, r, c)
        F[f"ever_{R}"] = at(box(ever) / l, r, c); F[f"fades_{R}"] = at(box(bare) / l, r, c); F[f"green_{R}"] = at(box(land) / o, r, c)
        for nm, g in (("winter", lo), ("summer", hi)):
            g = np.where(land, g, 0); mu = box(g) / l; F[f"mix_{nm}_{R}"] = at(np.sqrt(np.maximum(box(g * g) / l - mu * mu, 0)), r, c)
    if "view_direction" in d:                                       # what lies ahead of the camera, in three steps
        th = np.radians(d.view_direction.to_numpy())
        for nm, ds in (("ahead_near", (30, 60, 100, 150)), ("ahead_mid", (250, 400, 600, 800)), ("ahead_far", (1100, 1500, 2000))):
            for lab, g in (("winter", lo), ("summer", hi), ("fade", hi - lo)):
                F[f"{nm}_{lab}"] = np.mean([at(g, r - np.cos(th + o) * q / m, c + np.sin(th + o) * q / (m * kx)) for q in ds for o in (-.25, 0, .25)], 0)
    return t, "ok", pd.DataFrame(F, index=d.index).astype("float32")


def main(src, out):
    t0 = time.time(); d = pd.read_parquet(src).reset_index(drop=True); d["lon"], d["lat"] = Transformer.from_crs(27700, 4326, always_xy=True).transform(d.x.to_numpy(), d.y.to_numpy())
    i, j = np.floor(d.lat).astype(int), np.floor(d.lon).astype(int); a, b = ((i + 1 - d.lat) * SIDE).astype(int).clip(0, SIDE - 1), ((d.lon - j) * SIDE).astype(int).clip(0, SIDE - 1); jobs = [(k, g) for k, g in d.groupby([i, j, a, b])]; got = []; bad = []
    print(len(d), "points in", len(jobs), "parts", flush=True)
    with get_context("fork").Pool(4) as p:
        for n, (t, m, r) in enumerate(p.imap_unordered(part, jobs)):
            (got if r is not None else bad).append(r if r is not None else (t, m))
            if n % 60 == 0: print(n, round(time.time() - t0), "s", flush=True)
    r = pd.concat(got).reindex(d.index); pd.concat([d[["id"]], r], axis=1).to_parquet(out); print("finished", len(r), "points,", r.iloc[:, 0].notna().mean().round(4), "covered;", "missed", bad[:5], round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
