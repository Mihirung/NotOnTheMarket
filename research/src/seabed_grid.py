"""One complete seabed under viewshed_relief.py's window: fine surveys where there are any, a coarse grid between them.

Fine grids are used as they stand. Where they stop, the coarse grid carries the
shape and is shifted, smoothly, to meet the fine survey and the shoreline, so no
step shows at a join. Everything is metres above Ordnance Datum on the 1 m grid.

Usage: python seabed_grid.py <work dir> <coarse .tif> <out.npy> <fine grid> [<fine grid> ...]     (best fine grid first)
A fine grid is a .tif with its own position or a .npy from seabed_soundings.py; name.tif:-2.91 lowers it onto the land datum first.
"""
import sys

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy import ndimage as ndi

E0, N1, NY, NX = 180_000, 35_000, 5000, 7500
COARSE_TO_OD = -2.9                                   # the coarse grid is on lowest tide; Falmouth's is 2.9 m below Ordnance Datum


def onto(path, step, how, shift=0.0):
    if path.endswith(".npy"): return np.load(path)[::step, ::step] + shift          # already on this grid (seabed_soundings.py)
    with rasterio.open(path) as r:
        a = r.read(1).astype("float32"); bad = ~np.isfinite(a) | (a < -300) | (a > 900)
        if r.nodata is not None: bad |= a == r.nodata
        a[bad] = np.nan; o = np.full((NY // step, NX // step), np.nan, "float32")
        reproject(a, o, src_transform=r.transform, src_crs=r.crs or "EPSG:27700", src_nodata=np.nan, dst_nodata=np.nan,
                  dst_transform=from_origin(E0, N1, step, step), dst_crs="EPSG:27700", resampling=how, num_threads=4)
    return o + shift


def spread(val, known, rounds=(256, 128, 64, 32, 16, 8, 4, 2, 1)):
    """Known values carried smoothly into the gaps: wide averages first, then closer and closer ones, known cells held."""
    near = ndi.distance_transform_edt(~known, return_distances=False, return_indices=True); u = val[near[0], near[1]]
    for s in rounds:
        for _ in range(6): u = np.where(known, val, ndi.uniform_filter(u, 2 * s + 1, mode="nearest"))
    return u


def calm(z, sea, flat=0.12, rough=0.30, reach=24):
    """The ship's passes taken off flat ground. They stand 5 to 20 cm high and rule straight lines across sand; real ground
    that rough or rougher (rock, wrecks, moorings, the sides of a channel) is left exactly as surveyed. Worked at 2 m."""
    q = z[::2, ::2]; w = sea[::2, ::2].astype("float32"); g = lambda a, s: ndi.gaussian_filter(a * w, s) / np.maximum(ndi.gaussian_filter(w, s), .02)
    base = g(q, reach / 2); tilt = q - base; swell = g(base - g(base, reach / 2), 1); d = tilt - swell                      # less the ground's own slow curve
    amp = np.sqrt(g(d * d, reach / 2)); k = np.clip((amp - flat) / (rough - flat), 0, 1); k = k * k * (3 - 2 * k); k = np.where(np.abs(d) > .6, 1, k); k = np.maximum(k, ndi.gaussian_filter(k, 2))
    off = (d * (1 - k)).astype("float32"); o = np.repeat(np.repeat(off, 2, 0), 2, 1)[:z.shape[0], :z.shape[1]]
    print("ship's passes smoothed on", round(float((k < .5)[w > 0].mean()), 2), "of the sea, by", round(float(np.median(np.abs(off[(k < .5) & (w > 0)]))), 3), "m typically,", round(float(np.percentile(np.abs(off[w > 0]), 99)), 2), "m at most (99 in 100)")
    return np.where(sea, z - ndi.uniform_filter(o, 3), z)


if __name__ == "__main__":
    D, coarse, out = sys.argv[1:4]; k = 5
    sea = np.unpackbits(np.load(D + "/masks.npz")["sea"])[:NY * NX].reshape(NY, NX).astype(bool)
    fine = np.full((NY, NX), np.nan, "float32")
    for g in sys.argv[4:]:
        path, _, sh = g.partition(":"); a = onto(path, 1, Resampling.bilinear, float(sh or 0)); a[~sea] = np.nan
        both = np.isfinite(a) & np.isfinite(fine); new = np.isfinite(a) & ~np.isfinite(fine)
        print(path.split("/")[-1], "adds", round(float(new.sum() / sea.sum()), 3), "of the sea; against those before it, median gap",
              round(float(np.median((a - fine)[both])), 2) if both.any() else "-", "m, typical", round(float(np.median(np.abs((a - fine)[both]))), 2) if both.any() else "-", flush=True)
        fine[new] = a[new]
    s5 = sea[k // 2::k, k // 2::k]; f5 = fine[k // 2::k, k // 2::k]; c5 = onto(coarse, k, Resampling.cubic_spline, COARSE_TO_OD); 
    shaky = ~np.isfinite(c5) | (c5 > -1.5) | (ndi.minimum_filter(s5.astype("uint8"), 9) == 0)                                  # within 20 m of land, or drying, the coarse grid is mostly land: drawn from its neighbours instead
    c5 = spread(np.where(s5, np.nan_to_num(c5), -.3).astype("float32"), ~(shaky & s5))
    known = np.isfinite(f5) | ~s5; target = np.where(s5, f5, -.3); delta = spread(np.where(known, target - np.where(s5, c5, -.3), 0).astype("float32"), known)
    if np.isfinite(f5).any():
        q = np.isfinite(f5); print("coarse grid against the fine: typical miss", round(float(np.median(np.abs(c5 - f5)[q])), 2), "m")
    full5 = np.minimum(c5 + delta, -.1)
    row = (np.arange(NY) - k // 2) / k; col = (np.arange(NX) - k // 2) / k
    full = ndi.map_coordinates(full5, np.meshgrid(row, col, indexing="ij"), order=1, mode="nearest").astype("float32")
    have = np.isfinite(fine); t = np.clip(ndi.distance_transform_edt(have) / 12, 0, 1)                                       # twelve metres of blending at each join
    z = np.where(have, np.nan_to_num(fine) * t + full * (1 - t), full); z = calm(z, sea); z = np.where(sea, np.minimum(z, -.05), 0).astype("float32")
    np.save(out, z); w = np.zeros_like(sea); w[900:4250, 300:6900] = True; q = z[w & sea]
    print("in the model's window: fine survey under", round(float((have & w).sum() / (sea & w).sum()), 3), "of the sea; depths", np.percentile(q, [0, 5, 50, 95]).round(1))
    np.save(out.replace(".npy", "_fine.npy"), np.packbits(have))
