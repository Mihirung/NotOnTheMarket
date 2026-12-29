"""One complete seabed under viewshed_relief.py's window: fine surveys where there are any, a coarse grid between them.

Fine grids are used as they stand. Where they stop, the coarse grid carries the
shape and is shifted, smoothly, to meet the fine survey and the shoreline, so no
step shows at a join. Everything is metres above Ordnance Datum on the 1 m grid.

Usage: python seabed_grid.py <work dir> <coarse .tif> <out.npy> <fine grid> [<fine grid> ...]     (best fine grid first)
Beaches, rocks and mudflats come from the land survey, which was flown at low water: they are the ground it found
standing clear of the sea (DRY). It also caught boats, buoys and pontoons, so a piece standing apart from the shore only
counts if the water sounded around it is shallow. Old soundings a boat's length or more apart cannot draw a shape by themselves, but they
say how deep it is where nothing better reaches: give those files with a + in front.
A fine grid is a .tif with its own position or a .npz from seabed_soundings.py; name.tif:-2.91 lowers it onto the land datum first,
and ~ in front takes out the seams between a survey ship's passes.
"""
import sys

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy import ndimage as ndi

from relief_frame import E0, N1, NX, NY, WIN

DRY = -2.45                                           # the land survey met the water at -2.75 m everywhere in this window
COARSE_TO_OD = -2.9                                   # the coarse grid is on lowest tide; Falmouth's is 2.9 m below Ordnance Datum


def onto(path, step, how, shift=0.0):
    if path.endswith(".npz"):                                                       # already on this grid (seabed_soundings.py)
        a = np.load(path)["cm"][::step, ::step]; return np.where(a == -32768, np.nan, a / np.float32(100) + np.float32(shift)).astype("float32")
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
    that rough or rougher (rock, wrecks, moorings, the sides of a channel) is left exactly as surveyed. Where two passes meet
there can be a ragged seam up to a metre high but only a step or two wide: rough ground is therefore told by its middling
roughness, which a thin seam cannot raise, or by standing over 0.6 m proud for six metres each way. Worked at 2 m."""
    q = z[::2, ::2]; w = sea[::2, ::2].astype("float32"); g = lambda a, s: ndi.gaussian_filter(a * w, s) / np.maximum(ndi.gaussian_filter(w, s), .02)
    base = g(q, reach / 2); tilt = q - base; swell = g(base - g(base, reach / 2), 1); d = tilt - swell                      # less the ground's own slow curve
    amp = np.sqrt(g(d * d, reach / 2)); k = np.clip((amp - flat) / (rough - flat), 0, 1); k = k * k * (3 - 2 * k); 
    mid = ndi.zoom(ndi.median_filter(np.abs(d)[1::3, 1::3], 9), 3, order=1)[:d.shape[0], :d.shape[1]]; mid = np.pad(mid, [(0, d.shape[0] - mid.shape[0]), (0, d.shape[1] - mid.shape[1])], mode="edge")
    thick = ndi.binary_dilation(ndi.binary_opening(np.abs(d) > .6, np.ones((3, 3))), iterations=4); u = np.clip((mid - .06) / .07, 0, 1); k = np.where(thick, 1, np.minimum(k, u)); k = np.maximum(k * (np.abs(d) < 9), ndi.gaussian_filter(k, 2))
    off = (d * (1 - k)).astype("float32"); o = np.repeat(np.repeat(off, 2, 0), 2, 1)[:z.shape[0], :z.shape[1]]
    print("ship's passes smoothed on", round(float((k < .5)[w > 0].mean()), 2), "of the sea, by", round(float(np.median(np.abs(off[(k < .5) & (w > 0)]))), 3), "m typically,", round(float(np.percentile(np.abs(off[w > 0]), 99)), 2), "m at most (99 in 100)")
    return np.where(sea, z - ndi.uniform_filter(o, 3), z)


if __name__ == "__main__":
    D, coarse, out = sys.argv[1:4]; k = 5
    sea = np.unpackbits(np.load(D + "/masks.npz")["sea"])[:NY * NX].reshape(NY, NX).astype(bool)
    fine = np.full((NY, NX), np.nan, "float32")
    for g in [x for x in sys.argv[4:] if x[0] != "+"] + ["shore"]:
        path, _, sh = g.partition(":")
        if g == "shore":
            a = np.load(D + "/dtm.npy") / np.float32(100); s = ndi.binary_opening(sea & (a > DRY), iterations=2); lab, n = ndi.label(s | ~sea)
            own = np.zeros(n + 1, bool); own[np.unique(lab[~sea])] = True; own[0] = False; apart, m = ndi.label(s & ~own[lab]); near = ndi.grey_dilation(apart, size=(31, 31)); w = np.isfinite(fine) & (near > 0) & (apart == 0)
            c = np.bincount(near[w], minlength=m + 1); deep = np.bincount(near[w], weights=fine[w], minlength=m + 1) / np.maximum(c, 1); keep = (c > 60) & (deep > -4.5); keep[0] = False
            s = own[lab] & s | keep[apart]; a[~s] = np.nan; print("boats and moorings taken off:", int(m - keep.sum()), "pieces; rocks standing apart kept:", int(keep.sum()))
        elif path[0] == "~":                                                                       # seams between passes, one or two of its 2 m cells wide: the middle value of the ten metres round about
            a = onto(path[1:], 2, Resampling.bilinear, float(sh or 0)); w = np.isfinite(a); i = ndi.distance_transform_edt(~w, return_distances=False, return_indices=True); a = np.where(w, ndi.median_filter(a[i[0], i[1]], 5), np.nan)
            a = np.repeat(np.repeat(a, 2, 0), 2, 1); w = np.isfinite(a); a = np.where(w, ndi.uniform_filter(np.nan_to_num(a), 3) / np.maximum(ndi.uniform_filter(w.astype("float32"), 3), .1), np.nan).astype("float32"); a[~sea] = np.nan
        else: a = onto(path, 1, Resampling.bilinear, float(sh or 0)); a[~sea] = np.nan
        both = np.isfinite(a) & np.isfinite(fine); new = np.isfinite(a) & ~np.isfinite(fine)
        print(path.split("/")[-1], "adds", round(float(new.sum() / sea.sum()), 3), "of the sea; against those before it, median gap",
              round(float(np.median((a - fine)[both])), 2) if both.any() else "-", "m, typical", round(float(np.median(np.abs((a - fine)[both]))), 2) if both.any() else "-", flush=True)
        fine[new] = a[new]
    s5 = sea[k // 2::k, k // 2::k]; f5 = fine[k // 2::k, k // 2::k].copy(); far = ndi.distance_transform_edt(~np.isfinite(f5)) > 3
    for g in [x[1:] for x in sys.argv[4:] if x[0] == "+"]:
        path, _, sh = g.partition(":"); a = onto(path, 1, Resampling.bilinear, float(sh or 0)); w = np.isfinite(a); b = lambda q: q.reshape(NY // k, k, NX // k, k).sum((1, 3))
        n = b(w.astype("float32")); q = b(np.where(w, a, 0)) / np.maximum(n, 1); add = (n > 0) & s5 & far & ~np.isfinite(f5); f5[add] = q[add]; print("old soundings", path.split("/")[-1], "give", int(add.sum()), "depths in the gaps", flush=True)
    c5 = onto(coarse, k, Resampling.cubic_spline, COARSE_TO_OD); 
    shaky = ~np.isfinite(c5) | (c5 > -1.5) | (ndi.minimum_filter(s5.astype("uint8"), 9) == 0)                                  # within 20 m of land, or drying, the coarse grid is mostly land: drawn from its neighbours instead
    c5 = spread(np.where(s5, np.nan_to_num(c5), -.3).astype("float32"), ~(shaky & s5))
    known = np.isfinite(f5) | ~s5; target = np.where(s5, f5, -.3); delta = spread(np.where(known, target - np.where(s5, c5, -.3), 0).astype("float32"), known)
    if np.isfinite(f5).any():
        q = np.isfinite(f5); print("coarse grid against the fine: typical miss", round(float(np.median(np.abs(c5 - f5)[q])), 2), "m")
    full5 = np.minimum(c5 + delta, -.1); full5 = np.where(np.isfinite(f5), f5, full5)
    row = (np.arange(NY) - k // 2) / k; col = (np.arange(NX) - k // 2) / k
    full = ndi.map_coordinates(full5, np.meshgrid(row, col, indexing="ij"), order=1, mode="nearest").astype("float32")
    have = np.isfinite(fine); t = np.clip(ndi.distance_transform_edt(have) / 12, 0, 1)                                       # twelve metres of blending at each join
    z = np.where(have, np.nan_to_num(fine) * t + full * (1 - t), full); z = calm(z, sea); z = np.where(sea, z, 0).astype("float32")
    np.save(out, z); w = np.zeros_like(sea); w[N1 - WIN[3]:N1 - WIN[2], WIN[0] - E0:WIN[1] - E0] = True; q = z[w & sea]
    print("in the model's window: measured ground under", round(float((have & w).sum() / (sea & w).sum()), 3), "of the sea; depths", np.percentile(q, [0, 5, 50, 95]).round(1))
    np.save(out.replace(".npy", "_fine.npy"), np.packbits(have))
