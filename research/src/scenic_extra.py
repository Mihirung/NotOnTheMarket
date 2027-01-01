"""Two more measures for scenic_check.py, at the home nearest each photo: how far off the land across the water is, and how much of the ground within 100 m is built on.

Usage: python scenic_extra.py <work folder>
"""
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely
from scipy.spatial import cKDTree

import like_this_house_rank as R

E0, N1, RES = 40000, 700000, 30.
A = np.radians(np.arange(0, 360, 2.)); D = np.concatenate([np.arange(60, 3000, 30), np.arange(3000, 12000, 90), np.arange(12000, 30000, 240)]).astype(float)
DROP = D ** 2 * .87 / (2 * 6371000)


def far_shore(x, y):
    """Median distance to the first land seen beyond water, over the directions that have one; and the share of directions that do."""
    z = np.load("research/data/far30/far30_z.npy", mmap_mode="r"); wb = np.load("research/data/far30/far30_wb.npy", mmap_mode="r"); out = []
    for px, py in zip(x, y):
        ci = ((px + np.sin(A)[:, None] * D - E0) / RES).astype(int).clip(0, z.shape[1] - 1); ri = ((N1 - py - np.cos(A)[:, None] * D) / RES).astype(int).clip(0, z.shape[0] - 1)
        W = wb[ri, ci] > 0; Z = np.where(W & (z[ri, ci] < 30), 0, z[ri, ci] / 10.); g = z[int((N1 - py) / RES), int((px - E0) / RES)] / 10.
        s = (Z - (g + 4.5) - DROP) / D; prev = np.maximum.accumulate(np.c_[np.full(len(A), -9.), s[:, :-1]], 1); vis = s >= prev - 5e-5; sw = vis & W; first = np.where(sw.any(1), sw.argmax(1), 10 ** 6)
        land = vis & ~W & (np.arange(len(D))[None] > first[:, None]) & (D[None] > 300); has = land.any(1); out.append((np.median(D[land.argmax(1)[has]]) if has.sum() >= 3 else np.nan, has.mean(), sw.any(1).mean()))
    return np.array(out)


def one(job):
    cell, g = job; p = shapely.points(g.hx, g.hy); built = np.full(len(g), np.nan)
    b = np.concatenate([R.around(cell, "Building", 0), R.around(cell, "ImportantBuilding", 0)])
    if len(b):
        b = shapely.get_parts(b); t = shapely.STRtree(b); c = shapely.buffer(p, 100); i, j = t.query(c, "intersects"); a = shapely.area(shapely.intersection(c[i], b[j])); built = np.bincount(i, a, len(g)) / (np.pi * 100 ** 2)
    f = far_shore(g.hx, g.hy); return pd.DataFrame(dict(ID=g.ID.to_numpy(), built_100=built, far_shore_m=f[:, 0], across_deg=f[:, 1] * 360, water_deg=f[:, 2] * 360))


def main(work):
    d = pd.read_parquet(Path(work) / "photos.parquet", columns=["ID", "e", "n"]); xy = pq.read_table("research/data/ew_positions.parquet", columns=["x", "y"]).to_pandas().to_numpy(float)
    _, j = cKDTree(xy).query(d[["e", "n"]].to_numpy(), workers=4); d["hx"], d["hy"] = xy[j, 0], xy[j, 1]; d["cell"] = (d.hx // 10000).astype(int).astype(str) + "_" + (d.hy // 10000).astype(int).astype(str)
    with get_context("fork").Pool(4) as pool: o = pd.concat(pool.imap_unordered(one, list(d.groupby("cell")), chunksize=2), ignore_index=True)
    o.to_parquet(Path(work) / "extra.parquet"); print(len(o), o.describe().round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
