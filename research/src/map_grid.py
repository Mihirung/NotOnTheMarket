"""Share of each 50 m square that is built on, and that is wooded, for England and Wales (Ordnance Survey OpenMap Local), as two small grids.

Usage: python map_grid.py <out.npz>
"""
import sys
from multiprocessing import get_context
from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio.features import rasterize
from rasterio.transform import from_origin

OS = Path("research/data/osmap/cells")
E0, N1, RES, W, H = 40000, 700000, 50, 13200, 14800           # north edge as far30


def one(cell):
    a, b = map(int, cell.split("_")); tr = from_origin(a * 10000, (b + 1) * 10000, 5, 5); out = []
    for names in (("Building", "ImportantBuilding"), ("Woodland",)):
        g = [x for n in names for f in (OS / cell).glob(f"{n}_*.parquet") for x in gpd.read_parquet(f).geometry.array if x is not None and not x.is_empty]
        m = rasterize(((x, 1) for x in g), out_shape=(2000, 2000), transform=tr, dtype="uint8") if g else np.zeros((2000, 2000), "uint8")
        out.append(np.round(m.reshape(200, 10, 200, 10).mean((1, 3)) * 200).astype("uint8"))
    return a, b, out


def main(path):
    G = np.zeros((2, H, W), "uint8"); cells = sorted(p.name for p in OS.iterdir() if p.is_dir())
    with get_context("fork").Pool(3) as pool:
        for a, b, o in pool.imap_unordered(one, cells, chunksize=4):
            r, c = (N1 - (b + 1) * 10000) // RES, (a * 10000 - E0) // RES
            if 0 <= r <= H - 200 and 0 <= c <= W - 200: G[:, r:r + 200, c:c + 200] = o
    np.savez_compressed(path, built=G[0], wood=G[1]); print(len(cells), "squares; built on", round(float(G[0].mean() / 2), 2), "% wooded", round(float(G[1].mean() / 2), 2), "%")


if __name__ == "__main__":
    main(sys.argv[1])
