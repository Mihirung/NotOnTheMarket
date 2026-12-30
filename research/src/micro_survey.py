"""What the 1 m laser survey says about each house and its own ground: roofs, extensions, sheds, trees, clutter, slopes, cars.

One 5 km square at a time: the 1 m surface (first return) and bare ground from the Environment Agency. Trees are what stands
over 2 m off the buildings with a broken top; sheds, extensions and vans have a smooth one.
Every metre of ground goes to the nearest single-address home within 30 m; OS buildings split it into roof and garden and
roads are taken out. The surveys were flown before 2023, so they are tested on sales from January 2023 (micro_test.py).

    python micro_survey.py <folder with the two zips> <square, e.g. ST6070> <positions .parquet> <out .parquet>
"""
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import scipy.ndimage as ndi
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from scipy.spatial import cKDTree

OS, N, REACH = Path("research/data/osmap/cells"), 5000, 30.0
LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"


def corner(name):
    a, b = LETTERS.index(name[0]), LETTERS.index(name[1])
    return (((a % 5) * 5 + b % 5 - 10) * 100 + int(name[2:4])) * 1000, ((19 - (a // 5) * 5 - b // 5) * 100 + int(name[4:6])) * 1000


def raster(zip_path, e0, n0):
    """The 1 m grid of a square, north at the top; NaN where there is no survey."""
    out = np.full((N, N), np.nan, "float32")
    with zipfile.ZipFile(zip_path) as z:
        for f in [i for i in z.namelist() if i.lower().endswith(".tif")]:
            with MemoryFile(z.read(f)) as m, m.open() as r:
                a = r.read(1).astype("float32"); a[(a == r.nodata) | (np.abs(a) > 9000)] = np.nan
                x, y = int(round(r.bounds.left - e0)), int(round(n0 + N - r.bounds.top)); h, w = a.shape
                ys, xs = slice(max(y, 0), min(y + h, N)), slice(max(x, 0), min(x + w, N))
                if r.res[0] == 1 and ys.stop > ys.start and xs.stop > xs.start:
                    out[ys, xs] = a[ys.start - y:ys.stop - y, xs.start - x:xs.stop - x]
    return out


def layer(e0, n0, names):
    got = []
    for a in {e0 // 10000, (e0 + N - 1) // 10000}:
        for b in {n0 // 10000, (n0 + N - 1) // 10000}:
            for nm in names:
                got += [gpd.read_parquet(p) for p in (OS / f"{a}_{b}").glob(f"{nm}_*.parquet")]
    g = pd.concat(got).cx[e0:e0 + N, n0:n0 + N]
    return g.geometry


def means(lab, v, k, w=None):
    c = np.bincount(lab, w, k); return np.bincount(lab, v if w is None else v * w, k) / np.where(c > 0, c, np.nan)


def main(folder, name, positions, out):
    e0, n0 = corner(name); tr = from_origin(e0, n0 + N, 1, 1); F = Path(folder)
    S, G = (raster(F / f"{p}.zip", e0, n0) for p in ("lidar_composite_first_return_dsm", "lidar_composite_dtm")); H = S - G; ok = np.isfinite(H); H = np.nan_to_num(H); del S
    G = np.where(np.isfinite(G), G, np.nanmedian(G)).astype("float32")
    built = rasterize([(g, 1) for g in layer(e0, n0, ("Building", "ImportantBuilding"))], (N, N), transform=tr, dtype="uint8").astype(bool)
    road = rasterize([(g, 1) for g in layer(e0, n0, ("Road",)).buffer(3.5)], (N, N), transform=tr, dtype="uint8").astype(bool)
    m1 = ndi.uniform_filter(H, 3); sd = np.sqrt(np.maximum(ndi.uniform_filter(H * H, 3) - m1 * m1, 0)); core = ndi.minimum_filter(sd, 3)      # broken all round: a crown, not the edge of a roof
    V = np.where(~ndi.binary_dilation(built) & (H > 2) & (core > .45), H, 0).astype("float32"); del m1, core
    h = pd.read_parquet(positions); h = h[(h.x >= e0) & (h.x < e0 + N) & (h.y >= n0) & (h.y < n0 + N) & (h.n_uprn == 1)].drop_duplicates(["x", "y"]).reset_index(drop=True); k = len(h)
    row, col = (n0 + N - 1 - h.y).to_numpy(), (h.x - e0).to_numpy()
    seed = np.zeros((N, N), bool); seed[row, col] = True; who = np.full((N, N), -1, "int32"); who[row, col] = np.arange(k)
    dist, (iy, ix) = ndi.distance_transform_edt(~seed, return_indices=True); own = who[iy, ix]; del iy, ix, who
    mine = (dist <= REACH) & ok; roof = mine & built; land = mine & ~built & ~road
    Hs = ndi.uniform_filter(H, 3); gy, gx = np.gradient(Hs); slope = np.degrees(np.arctan(np.hypot(gx, gy))); rough = np.abs(H - ndi.median_filter(H, 3))
    R = own[roof]; hr = H[roof]; D = pd.DataFrame({"uprn": h.uprn}); D["roof_m2"] = np.bincount(R, minlength=k); D["roof_h"] = means(R, hr, k)
    D["roof_uneven"] = np.sqrt(np.maximum(means(R, hr ** 2, k) - D.roof_h ** 2, 0)); D["roof_fussy"] = means(R, rough[roof], k)
    D["roof_low"] = means(R, ((hr > 1.8) & (hr < 3.7)).astype(float), k); D["roof_flat"] = means(R, ((slope[roof] < 12) & (hr > 1.8)).astype(float), k)
    pitched = roof & (slope > 20) & (slope < 60); q = own[pitched]; a = np.arctan2(-gx[pitched], gy[pitched]); w = np.bincount(q, minlength=k)
    c1, s1, c2, s2 = (np.bincount(q, f(m * a), k) / np.where(w > 0, w, np.nan) for m in (2, 4) for f in (np.cos, np.sin))
    D["roof_two_way"], D["roof_four_way"] = np.hypot(c1, s1), np.hypot(c2, s2); D["roof_south"] = np.bincount(q, (np.cos(a) < -.5).astype(float), k) / np.where(D.roof_m2 > 0, D.roof_m2, np.nan)
    L = own[land]; hl = H[land]; vl = V[land]; D["land_m2"] = np.bincount(L, minlength=k)
    D["tree_share"] = means(L, (vl > 3).astype(float), k); D["bush_share"] = means(L, ((hl > .4) & (hl < 2.2)).astype(float), k); D["bare_share"] = means(L, (hl < .12).astype(float), k)
    D["clutter"] = means(L, np.minimum(rough[land], 3), k)
    shed = land & (H > 1.8) & (H < 4) & (V < .5) & (slope < 25); D["shed_m2"] = np.bincount(own[shed], minlength=k)
    top = np.zeros(k); np.maximum.at(top, own[mine], V[mine]); D["tree_top"] = top; D["tree_over_roof"] = top - D.roof_h
    near = ndi.uniform_filter((V > 3).astype("float32"), 81); D["trees_around"] = near[row, col]; D["treeless_plot"] = D.trees_around - D.tree_share
    Gs = ndi.uniform_filter(G, 3); dy, dx = np.gradient(Gs); D["land_slope"] = means(L, np.degrees(np.arctan(np.hypot(dx, dy)))[land], k); D["land_steps"] = means(L, np.abs(G - ndi.uniform_filter(G, 5))[land], k)
    rd, (ry, rx) = ndi.distance_transform_edt(~road, return_indices=True); D["road_near"] = rd[row, col]; D["above_road"] = Gs[row, col] - Gs[ry[row, col], rx[row, col]]; del ry, rx
    for nm, lo, hi, amin, amax, side in (("cars", 1.15, 2.1, 5, 16, 6), ("vans", 2.1, 3.5, 9, 32, 9)):
        blob, n = ndi.label(land & (H > lo * .7) & (V < .5)); idx = np.arange(1, n + 1); area = np.bincount(blob.ravel(), minlength=n + 1)[1:]; peak = ndi.maximum(H, blob, idx)
        box = ndi.find_objects(blob); long = np.array([max(b[0].stop - b[0].start, b[1].stop - b[1].start) for b in box]); good = (area >= amin) & (area <= amax) & (peak > lo) & (peak < hi) & (long <= side) & (long >= 3)
        cy, cx = np.array([(b[0].start + b[0].stop) // 2 for b in box])[good], np.array([(b[1].start + b[1].stop) // 2 for b in box])[good]; D[nm] = np.bincount(own[cy, cx], minlength=k)
    t = cKDTree(np.c_[h.x, h.y]); _, nb = t.query(np.c_[h.x, h.y], 9); nb = nb[:, 1:]
    for c in ("roof_m2", "roof_h", "roof_low", "tree_share", "bush_share", "bare_share", "shed_m2", "clutter", "land_m2"):
        v = D[c].to_numpy(float); D[c + "_vs"] = v - np.nanmedian(v[nb], 1)
    D["surveyed"] = np.bincount(own[dist <= REACH], ok[dist <= REACH], k) / np.maximum(np.bincount(own[dist <= REACH], minlength=k), 1); D["square"] = name
    D.to_parquet(out); print(name, k, "homes; surveyed", round(float(D.surveyed.mean()), 3)); print(D.describe(percentiles=[.1, .5, .9]).T[["mean", "10%", "50%", "90%"]].round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:5])
