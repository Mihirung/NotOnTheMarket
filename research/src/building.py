"""The building itself, home by home: its outline, its bulk, how it joins its neighbours, its age, and what its certificate says of size and rooms.

What shows from outside: the outline on Ordnance Survey's open map (area, long and short side, how square it is, corners, wings), how many homes share it (one: detached, two: a pair, more: a terrace or
block), each home's share of it, height, storeys and depth from the laser survey, the gap to the next building. From the energy certificate: type, join, age band, floor area and habitable rooms. No price.

facts(want) -> one row for each wanted home (sorted property numbers), unknown where we do not know.
Usage: PYTHONPATH=research/src python research/src/building.py <want.npy> <out.parquet>
Contains OS data (c) Crown copyright. Contains Environment Agency and Natural Resources Wales laser survey data. Energy certificates: Open Government Licence.
"""
import sys
import time
import warnings
from multiprocessing import get_context

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import shapely

import grain as R
import scene as S

warnings.filterwarnings("ignore")
SHAPE = ["outline", "long", "short", "square", "corners", "wings", "sharing", "share", "gap"]; LASER = ["storeys", "height", "depth_m"]; PAPER = ["floor", "rooms", "room_size", "age", "flat", "bungalow", "detached", "semi", "end", "mid", "floors_deep"]
AGES = [("before 1900", 1880), ("1900", 1915), ("1930", 1940), ("1950", 1958), ("1967", 1971), ("1976", 1979), ("1983", 1987), ("1991", 1993), ("1996", 1999), ("2003", 2005), ("2007", 2009), ("2012", 2015)]


def outlines(c, x, y, t):
    """Outline facts for the homes numbered t; x, y are all the homes of the square, so that we know how many share each outline."""
    b = R.read(c, "Building"); o = np.full((len(t), len(SHAPE)), np.nan, np.float32)
    if b is None or not len(b): return o
    g = shapely.get_parts(shapely.force_2d(b.geometry.to_numpy())); w, k = [], []; tree = shapely.STRtree(g); i, j = tree.query(shapely.points(x[t], y[t]), predicate="dwithin", distance=10.)
    if not len(i): return o
    d = shapely.distance(shapely.points(x[t][i], y[t][i]), g[j]); q = np.lexsort((d, i)); i, j = i[q], j[q]; first = np.r_[True, i[1:] != i[:-1]]; w, k = i[first], j[first]; u, inv = np.unique(k, return_inverse=True); q = g[u]; a = shapely.area(q)
    pts = shapely.STRtree(shapely.points(x, y)); m = np.bincount(pts.query(q, predicate="dwithin", distance=1.5)[0], minlength=len(u)).clip(1); e = shapely.get_coordinates(shapely.oriented_envelope(q)).reshape(len(u), -1, 2); s1 = np.hypot(*(e[:, 1] - e[:, 0]).T); s2 = np.hypot(*(e[:, 2] - e[:, 1]).T)
    n, z = tree.query(shapely.box(*(shapely.bounds(q) + [-20, -20, 20, 20]).T)); ok = u[n] != z; n, z = n[ok], z[ok]; gap = np.full(len(u), 30.); np.minimum.at(gap, n, shapely.distance(q[n], g[z]))
    v = np.column_stack([a, np.maximum(s1, s2), np.minimum(s1, s2), a / np.maximum(s1 * s2, 1), np.minimum(shapely.get_num_coordinates(shapely.simplify(q, .8)) - 1, 40), 1 - a / np.maximum(shapely.area(shapely.convex_hull(q)), 1), m, a / m, gap]); o[w] = v[inv]; return o


def one(f):
    h = pq.read_table(f, columns=["uprn", "x", "y"] + LASER).to_pandas(); k = h.uprn.to_numpy("int64"); i = np.minimum(np.searchsorted(WANT, k), len(WANT) - 1); t = np.nonzero(WANT[i] == k)[0]
    if not len(t): return None
    return pd.DataFrame(np.hstack([outlines(f.stem, h.x.to_numpy(float), h.y.to_numpy(float), t), h[LASER].to_numpy(np.float32)[t]]), columns=SHAPE + LASER).assign(uprn=k[t])


def paper(want):
    """The newest certificate that gives each fact."""
    L = []; u = pa.array(want)
    for y in range(2026, 2007, -1):
        t = pq.read_table(f"research/data/epc/certificates_{y}.parquet", columns=["uprn", "lodged", "ptype", "form", "age", "area", "rooms"]); t = t.set_column(0, "uprn", pc.cast(t["uprn"], pa.int64(), safe=False)); L.append(t.filter(pc.is_in(t["uprn"], u)).to_pandas())
    e = pd.concat(L).sort_values("lodged", ascending=False); e["area"] = pd.to_numeric(e.area, errors="coerce").where(lambda s: s.between(15, 1500)); e["rooms"] = pd.to_numeric(e.rooms, errors="coerce").where(lambda s: s.between(1, 25)); a = e.age.fillna("").astype(str).str.replace("England and Wales: ", ""); yr = pd.to_numeric(a.where(a.str.fullmatch(r"(18|19|20)\d\d")), errors="coerce")
    for p, v in AGES: yr = yr.where(~a.str.startswith(p) | yr.notna(), v)
    e["age"] = yr; e["form"] = e.form.where(e.form.fillna("").str.contains("erra|etach")); e["ptype"] = e.ptype.where(e.ptype.isin(["House", "Flat", "Bungalow", "Maisonette"])); g = e.groupby("uprn").first()
    o = pd.DataFrame({"floor": g.area, "rooms": g.rooms, "room_size": g.area / g.rooms, "age": g.age}); ty, fo = g.ptype, g.form
    o["flat"] = ty.isin(["Flat", "Maisonette"]).astype(float).where(ty.notna()); o["bungalow"] = (ty == "Bungalow").astype(float).where(ty.notna())
    for n, p in (("detached", "Detached"), ("semi", "Semi-Detached"), ("end", "End-Terrace"), ("mid", "Mid-Terrace")): o[n] = fo.isin([p, "Enclosed " + p]).astype(float).where(fo.notna())
    return o


def facts(want, workers=3):
    global WANT
    WANT = want; t = time.time(); L = []
    with get_context("fork").Pool(workers) as p:
        for i, r in enumerate(p.imap_unordered(one, CELLS or S.cells(), chunksize=2)):
            if r is not None: L.append(r)
            if i % 300 == 0: print(i, round(time.time() - t), "s", flush=True)
    o = pd.concat(L).drop_duplicates("uprn").set_index("uprn").reindex(want); o = o.join(paper(want)); o["floors_deep"] = (o.floor / o.share).clip(.2, 6).where(o.flat != 1); return o


CELLS = None
if __name__ == "__main__":
    want = np.unique(np.load(sys.argv[1], allow_pickle=True).astype("int64")); o = facts(want); o.reset_index().to_parquet(sys.argv[2]); print(len(o), "homes; known:", o.notna().mean().round(2).to_dict())
