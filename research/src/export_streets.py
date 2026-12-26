"""Street map for the homes map: every named street, road number, park, station and landmark in England and Wales.

The page may not load map tiles from another server, so this adds street-level detail to the site's own base map
(basemap.py keeps the coast, towns, woods, water and through roads for the wider views).

  t/<id>.json   blocks of 10 km cells, split until each is small enough to load quickly:
                {"n": [names], "r": [[class, name, number, line]], "g": [[kind, name, ring]], "i": [[kind, name, lat, lon]]}
                lines and rings are Google-encoded polylines (1e-5 degree)
  streets.json  {"tiles": [[id, south, west, north, east]], "shields": [[number, class, lat, lon]]} for the wider views

Sources (OGL): OS OpenMap Local, OS Open Greenspace; station names as on the site (export_travel.py).

Usage: python research/src/export_streets.py <out_dir>
"""
import glob
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from pyproj import Transformer

CELLS = Path("research/data/osmap/cells")
GREEN = "/vsizip/research/data/amenity/greenspace/opgrsp_gpkg_gb.zip/Data/opgrsp_gb.gpkg"
CLASS = {"Motorway": "m", "Primary Road": "p", "A Road": "a", "B Road": "b", "Minor Road": "n", "Local Road": "l", "Shared Use Carriageway": "l"}
TOL = {"m": 4, "p": 4, "a": 4, "b": 3, "n": 2.5, "l": 2}
PARK = {"Public Park Or Garden": "p", "Playing Field": "p", "Play Space": None, "Golf Course": "g", "Cemetery": "c", "Religious Grounds": None}
POI = {"Hospital": "h", "Primary Education": "s", "Secondary Education": "s", "Non State Secondary Education": "s", "Non State Primary Education": "s",
       "Further Education": "u", "Higher or University Education": "u", "Museum": "m", "Art Gallery": "m", "Library": "l", "Place Of Worship": "w",
       "Sports And Leisure Centre": "e", "Post Office": "o"}
BIG = 1_500_000
TO_LL = Transformer.from_crs(27700, 4326, always_xy=True)


def poly(xy):
    """Google's encoded polyline, 1e-5 degree."""
    lo, la = TO_LL.transform(xy[:, 0], xy[:, 1])
    q = np.round(np.column_stack([la, lo]) * 1e5).astype("int64"); d = np.vstack([q[:1], np.diff(q, axis=0)])
    d = d[np.r_[True, (d[1:] != 0).any(1)]].ravel()
    out = []
    for v in np.where(d < 0, ~(d << 1), d << 1).tolist():
        while v >= 32:
            out.append(chr((32 | (v & 31)) + 63)); v >>= 5
        out.append(chr(v + 63))
    return "".join(out)


def cell(c):
    cx, cy = map(int, c.split("_")); fs = glob.glob(f"{CELLS}/{c}/Road_*.parquet"); R, I, S = [], [], []
    if fs:
        g = pd.concat([gpd.read_parquet(f) for f in fs]); m = shapely.get_coordinates(shapely.line_interpolate_point(g.geometry.values, .5, normalized=True))
        g = g[(m // 10000 == [cx, cy]).all(1)]
        k = g.CLASSIFICA.str.replace(", Collapsed Dual Carriageway", "", regex=False).map(CLASS)
        k = k.where(k.notna() | g.DISTNAME.isna(), "l"); g, k = g[k.notna().to_numpy()], k[k.notna()]          # unnamed private drives are left out
        for (cl, name, num), x in g.groupby([k.to_numpy(), g.DISTNAME.fillna("").to_numpy(), g.ROADNUMBER.fillna("").to_numpy()]):
            L = shapely.line_merge(shapely.union_all(x.geometry.values)) if len(x) > 1 else x.geometry.values[0]
            parts = shapely.get_parts(shapely.simplify(L, TOL[cl]))
            R += [[cl, name, num, poly(shapely.get_coordinates(q))] for q in parts]
            if num and cl in "mpa":
                q = parts[np.argmax(shapely.length(parts))]; lo, la = TO_LL.transform(*shapely.get_coordinates(shapely.line_interpolate_point(q, .5, normalized=True))[0])
                S.append([num, cl, round(la, 4), round(lo, 4), float(shapely.length(q))])
    for f in glob.glob(f"{CELLS}/{c}/ImportantBuilding_*.parquet"):
        b = gpd.read_parquet(f); b = b[b.DISTNAME.notna() & b.CLASSIFICA.isin(POI)]
        for r in b.assign(a=shapely.area(b.geometry.values)).sort_values("a", ascending=False).drop_duplicates("DISTNAME").itertuples():
            p = r.geometry.centroid
            if (p.x // 10000, p.y // 10000) == (cx, cy):
                lo, la = TO_LL.transform(p.x, p.y); I.append([POI[r.CLASSIFICA], r.DISTNAME, round(la, 5), round(lo, 5)])
    return c, R, I, S


def main(out):
    out = Path(out); (out / "t").mkdir(parents=True, exist_ok=True)
    g = pd.read_parquet("research/data/geo_postcode.parquet", columns=["lat", "lon"])
    e, n = Transformer.from_crs(4326, 27700, always_xy=True).transform(g.lon.to_numpy(), g.lat.to_numpy())
    cells = sorted({f"{int(a)}_{int(b)}" for a, b in zip(e // 1e4, n // 1e4) if np.isfinite(a) and np.isfinite(b)}); cells = [c for c in cells if (CELLS / c).exists()]
    D = {c: {"r": [], "g": [], "i": []} for c in cells}; shields = []
    with Pool(4) as pool:
        for c, R, I, S in pool.imap_unordered(cell, cells, chunksize=8):
            D[c]["r"], D[c]["i"] = R, I; shields += S
    P = pyogrio.read_dataframe(GREEN, layer="greenspace_site", columns=["function", "distinctive_name_1"])
    P["k"] = P.function.map(PARK); a = shapely.area(P.geometry.values); P = P[P.k.notna() & ((a > 4000) | (P.distinctive_name_1.notna() & (a > 1500)))]
    for r in P.itertuples():
        for q in shapely.get_parts(r.geometry):
            p = q.centroid; c = f"{int(p.x // 1e4)}_{int(p.y // 1e4)}"
            if c in D and q.area > 1500:
                D[c]["g"].append([r.k, r.distinctive_name_1 or "", poly(shapely.get_coordinates(shapely.get_exterior_ring(shapely.simplify(q, 4))))])
    for name, la, lo, *_ in json.load(open("research/outputs/site5/stations.json")):
        x, y = TO_BNG.transform(lo, la); c = f"{int(x // 1e4)}_{int(y // 1e4)}"
        if c in D:
            D[c]["i"].append(["t", name, round(la, 5), round(lo, 5)])
    size = {c: len(json.dumps(D[c], ensure_ascii=False).encode()) for c in cells}; index = []; total = 0

    def write(inside):
        nonlocal total
        """Halve the group along its longer side, by size, until it is small enough to load quickly."""
        if sum(size[c] for c in inside) > BIG and len(inside) > 1:
            xy = np.array([[int(v) for v in c.split("_")] for c in inside]); ax = int(np.ptp(xy[:, 1]) > np.ptp(xy[:, 0])); o = np.lexsort((xy[:, 1 - ax], xy[:, ax]))
            w = np.cumsum([size[inside[i]] for i in o]); k = int(np.clip(np.searchsorted(w, w[-1] / 2), 1, len(o) - 1))
            write([inside[i] for i in o[:k]]); write([inside[i] for i in o[k:]])
            return
        x, y = min(int(c.split("_")[0]) for c in inside), min(int(c.split("_")[1]) for c in inside); id_ = f"{x}_{y}"
        while id_ in {i[0] for i in index}:
            id_ += "b"
        names = {}; ix = lambda v: names.setdefault(v, len(names)); ix("")
        F = {"n": None, "r": [[k, ix(a), ix(b), q] for c in inside for k, a, b, q in D[c]["r"]],
             "g": [[k, ix(a), q] for c in inside for k, a, q in D[c]["g"]], "i": [[k, ix(a), la, lo] for c in inside for k, a, la, lo in D[c]["i"]]}
        F["n"] = list(names); s = json.dumps(F, ensure_ascii=False, separators=(",", ":")); (out / "t" / f"{id_}.json").write_text(s); total += len(s.encode())
        xs, ys = [int(c.split("_")[0]) for c in inside], [int(c.split("_")[1]) for c in inside]
        lo, la = TO_LL.transform([min(xs) * 1e4, (max(xs) + 1) * 1e4, min(xs) * 1e4, (max(xs) + 1) * 1e4], [min(ys) * 1e4, min(ys) * 1e4, (max(ys) + 1) * 1e4, (max(ys) + 1) * 1e4])
        index.append([id_, *[round(float(v), 4) for v in (min(la), min(lo), max(la), max(lo))]])

    write(cells)
    S = pd.DataFrame(shields, columns=["num", "cl", "la", "lo", "len"]).query("len > 1200").sort_values("len", ascending=False)
    json.dump({"tiles": index, "shields": S[["num", "cl", "la", "lo"]].values.tolist()}, open(out / "streets.json", "w"), separators=(",", ":"))
    print(f"{len(index)} squares, {total / 1e6:.0f} MB; {sum(len(D[c]['r']) for c in cells):,} streets, {sum(len(D[c]['g']) for c in cells):,} parks, {sum(len(D[c]['i']) for c in cells):,} places; {len(S):,} road numbers")


TO_BNG = Transformer.from_crs(4326, 27700, always_xy=True)
if __name__ == "__main__":
    main(sys.argv[1])
