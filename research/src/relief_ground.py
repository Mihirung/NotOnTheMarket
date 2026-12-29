"""Land survey tiles and the map's water and buildings onto the model's 1 m frame.

Reads the Environment Agency's 1 m composite tiles (first return, so trees and roofs as flown, and bare ground), and
OS OpenMap Local's tidal water and buildings. Sea is tidal water where the bare ground lies under 0.4 m.

Usage: python relief_ground.py <work dir> <folder of tile zips> <OS cells folder>
Writes fz.npy, dtm.npy (whole centimetres, -32768 where nothing was measured) and masks.npz. Grids already there are added to.
"""
import glob
import os
import sys
import zipfile

import geopandas as gpd
import numpy as np
from scipy import ndimage as ndi
import rasterio
import shapely
from rasterio import features
from rasterio.transform import from_origin

from relief_frame import E0, N1, NX, NY


def tiles(name, key, D, Z):
    p = f"{D}/{name}.npy"; A = np.load(p) if os.path.exists(p) else np.full((NY, NX), -32768, "int16"); assert A.shape == (NY, NX), "grids from another frame"
    for z in sorted(glob.glob(f"{Z}/*{key}*.zip")):
        for k in [x for x in zipfile.ZipFile(z).namelist() if x.lower().endswith(".tif")]:
            with rasterio.open(f"zip://{z}!{k}") as r: a = r.read(1); x, y = int(round(r.bounds.left)) - E0, N1 - int(round(r.bounds.top))
            r0, r1, c0, c1 = max(y, 0), min(y + a.shape[0], NY), max(x, 0), min(x + a.shape[1], NX)
            if r1 <= r0 or c1 <= c0: continue
            a = a[r0 - y:r1 - y, c0 - x:c1 - x]; ok = np.isfinite(a) & (a > -300) & (a < 300); q = A[r0:r1, c0:c1]; q[ok] = np.round(a[ok] * 100)
            print(name, z.split("/")[-1], "measured on", round(float(ok.mean()), 3))
    np.save(p, A); return A


def no_false_land(first, sea):
    """Small islands on the map where the survey saw nothing but level water, joined to the water round them."""
    lab, n = ndi.label(~sea); area = np.bincount(lab.ravel(), minlength=n + 1); sea = sea.copy()
    for k, w in enumerate(ndi.find_objects(lab), 1):
        if area[k] > 5000: continue
        w = tuple(slice(max(q.start - 6, 0), q.stop + 6) for q in w); here = lab[w] == k; z = np.asarray(first[w]) / 100; lo, mid, hi = np.percentile(z[here], (2, 50, 98)); round_about = np.median(z[(lab[w] == 0)])
        if hi - lo < .3 and abs(mid - round_about) < .2: sea[w] |= here
    print("not land after all:", int((lab > 0).sum() - (~sea).sum()), "square metres"); return sea


if __name__ == "__main__":
    D, Z, C = sys.argv[1:4]; tiles("fz", "first_return", D, Z); g = tiles("dtm", "_dtm_", D, Z)
    box = shapely.box(E0, N1 - NY, E0 + NX, N1)
    def layer(*names):
        out = []
        for a in range(E0 // 10_000 - 1, (E0 + NX) // 10_000 + 1):
            for b in range((N1 - NY) // 10_000 - 1, N1 // 10_000 + 1):
                for n in names:
                    for f in glob.glob(f"{C}/{a}_{b}/{n}_*.parquet"): out += [x for x in gpd.read_parquet(f).geometry if x.intersects(box)]
        return features.rasterize(((x, 1) for x in out), out_shape=(NY, NX), transform=from_origin(E0, N1, 1, 1), fill=0, dtype="uint8").astype(bool)
    tide = layer("TidalWater"); bld = layer("Building", "ImportantBuilding"); sea = tide & (g < 40)
    print("sea", round(float(sea.mean()), 3), "buildings", round(float(bld.sum() / 1e6), 3), "km2; land with no survey", int((~tide & (g == -32768)).sum()))
    sea = no_false_land(np.load(D + "/fz.npy", mmap_mode="r"), sea)
    np.savez_compressed(D + "/masks.npz", sea=np.packbits(sea), bld=np.packbits(bld))
