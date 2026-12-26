"""Plot boundaries for the likely-seller map, one council at a time.

Reads a council's INSPIRE Index Polygons (HM Land Registry, Open Government Licence: the outline of every
registered freehold title) and writes, to a folder OUTSIDE the repository:

  p/<tile>.json   5 km squares: ["p", m2, [lon, lat, dlon, dlat...]] for each plot, ["b", [...]] for each building
                  (OS OpenMap Local); coordinates are degrees x 1e6, delta-coded
  w/<AREA>.json   homes put on their own plot: [postcode, type, year, price k, value k, lat, lon, m2, [outline]]
  plots.json      the squares, and the postcode areas with placed homes

How a home is placed: its sale record is matched to its property key, the key to a planning application, and the
application's map position to an address point in the same postcode. A position is refused if it is the postcode's
own centre, if it is shared by two properties, or if it is more than 1.5 m from an address point.

Usage: python research/src/export_plots.py <council.gml> <seller_map_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import shapely
from pyproj import Transformer

TO_LL = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)
TO_EN = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)
TILE = 5000


def coded(geoms):
    """Outer rings as delta-coded degrees x 1e6, simplified to 25 cm."""
    rings = shapely.get_exterior_ring(shapely.simplify(np.asarray(geoms), .25))
    xy, idx = shapely.get_coordinates(rings, return_index=True)
    lon, lat = TO_LL.transform(xy[:, 0], xy[:, 1])
    q = np.round(np.column_stack([lon, lat]) * 1e6).astype("int64")
    cut = np.flatnonzero(np.diff(idx)) + 1
    return [np.vstack([a[:1], np.diff(a[:-1], axis=0)]).ravel().tolist() for a in np.split(q, cut)]      # the last point repeats the first


def dump(path, rows):
    path.write_text("[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n]\n")


def homes_table(src, box):
    """The map's own homes (export_seller_map.py) for the postcode areas in reach, one row each."""
    rows = []
    for a, s, w, n, e, _ in json.load(open(src / "areas.json")):
        if s > box[3] or n < box[1] or w > box[2] or e < box[0]:
            continue
        for p, la, lo, h in json.load(open(src / "homes" / f"{a}.json")):
            rows += [(a, p, la, lo, *h[i:i + 5]) for i in range(0, len(h), 5)]
    return pd.DataFrame(rows, columns=["area", "postcode", "lat", "lon", "c", "t", "v", "y", "k"])


def main(gml, src, out):
    src, out = Path(src), Path(out).resolve()
    assert Path.cwd().resolve() not in out.parents, "write outside the repository: this is home-level data"
    for d in "pw":
        (out / d).mkdir(parents=True, exist_ok=True)
    g = gpd.read_file(gml, columns=["INSPIREID"]).geometry.values
    g = np.asarray(g); m2 = shapely.area(g); tree = shapely.STRtree(g)
    b = shapely.total_bounds(g); (w, s), (e, n) = TO_LL.transform(b[0], b[1]), TO_LL.transform(b[2], b[3])
    code = coded(g); tiles = {}
    mid = shapely.get_coordinates(shapely.point_on_surface(g))
    for i, (x, y) in enumerate((mid // TILE).astype(int)):
        tiles.setdefault((x, y), []).append(["p", int(round(m2[i])), code[i]])
    for cx in range(int(b[0] // 10000), int(b[2] // 10000) + 1):
        for cy in range(int(b[1] // 10000), int(b[3] // 10000) + 1):
            for f in Path(f"research/data/osmap/cells/{cx}_{cy}").glob("Building_*.parquet"):
                B = np.asarray(shapely.get_parts(gpd.read_parquet(f).geometry.values)); m = shapely.get_coordinates(shapely.centroid(B))
                k = (m // 10000 == [cx, cy]).all(1); B, m = B[k], m[k]                      # cells overlap: each building once
                for q, t in zip(coded(B), (m // TILE).astype(int)):
                    if tuple(t) in tiles:
                        tiles[tuple(t)].append(["b", q])
    index = []
    for (x, y), rows in tiles.items():
        dump(out / "p" / f"{x}_{y}.json", rows)
        lo, la = TO_LL.transform([x * TILE, (x + 1) * TILE, x * TILE, (x + 1) * TILE], [y * TILE, y * TILE, (y + 1) * TILE, (y + 1) * TILE])
        index.append([f"{x}_{y}", *[round(float(v), 5) for v in (min(la), min(lo), max(la), max(lo))]])

    # homes on their own plot
    T = homes_table(src, (w, s, e, n)); E, N = TO_EN.transform(T.lon.to_numpy(), T.lat.to_numpy())
    T = T.assign(E=E, N=N)[(E >= b[0]) & (E <= b[2]) & (N >= b[1]) & (N <= b[3])]
    T = T[~T.duplicated(["postcode", "t", "y", "k", "v"], keep=False)]
    pcs = pa.array(T.postcode.unique())
    tx = pq.read_table("research/data/live/transactions.parquet", columns=["key", "year", "month", "price", "ptype", "postcode"])
    tx = tx.filter(pc.is_in(pc.cast(tx["postcode"], pa.string()), value_set=pcs)).to_pandas()
    tx = tx.sort_values(["key", "year", "month"]).groupby("key").tail(1)
    tx = tx.assign(postcode=tx.postcode.astype(str), t=tx.ptype.astype(str).map({k: i for i, k in enumerate("DSTF")}),
                   k=np.maximum(1, np.round(tx.price / 1000)).astype(int), y=tx.year.astype(int))
    tx = tx[~tx.duplicated(["postcode", "t", "y", "k"], keep=False)][["key", "postcode", "t", "y", "k"]]
    T = T.merge(tx, on=["postcode", "t", "y", "k"], how="inner")
    A = pq.read_table("research/data/planning/applications.parquet", columns=["key", "location_x", "location_y"])
    A = A.filter(pc.is_in(A["key"], value_set=pa.array(T.key.unique(), type=A.schema.field("key").type))).to_pandas().dropna()
    A["E"], A["N"] = TO_EN.transform(A.location_x.to_numpy(), A.location_y.to_numpy())
    A["spot"] = A.E.round().astype(int).astype(str) + "_" + A.N.round().astype(int).astype(str)
    A = A[A.groupby("spot").key.transform("nunique") == 1].drop_duplicates(["key", "spot"])       # a spot shared by two properties is not a house
    H = pd.concat([pd.read_parquet(f"research/outputs/site5_cache/houses/{a}.parquet", columns=["postcode", "e", "n", "cell", "h3"]) for a in T.area.unique()])
    M = A.merge(T, on="key", suffixes=("", "_pc"))
    M = M[np.hypot(M.E - M.E_pc, M.N - M.N_pc) > 3]                                               # the postcode's own centre says nothing
    M = M.merge(H, on="postcode"); M["gap"] = np.hypot(M.E - M.e, M.N - M.n)
    M = M[M.gap <= 1.5].sort_values("gap").drop_duplicates("key")
    M = M[~M.duplicated(["e", "n"], keep=False)]
    hi, gi = tree.query(shapely.points(M.e, M.n), predicate="within")
    one = pd.DataFrame({"h": hi, "g": gi, "a": m2[gi]}).sort_values("a").drop_duplicates("h").set_index("h")
    M = M.reset_index(drop=True).join(one, how="inner")
    lo, la = TO_LL.transform(M.e.to_numpy(), M.n.to_numpy())
    M["lo"], M["la"] = lo, la
    for a, x in M.groupby("area"):
        dump(out / "w" / f"{a}.json", [[r.postcode, int(r.t), int(r.y), int(r.k), int(r.v), round(r.la, 6), round(r.lo, 6), int(round(r.a)), code[int(r.g)]] for r in x.itertuples()])
    json.dump({"tiles": index, "areas": sorted(M.area.unique())}, open(out / "plots.json", "w"), separators=(",", ":"))

    # do the placed homes look right? the building's address count should fit the type of home on the sale record
    chk = pd.concat([pd.read_parquet(f"research/outputs/national/plots/{int(c) // 1000}_{int(c) % 1000}.parquet", columns=["h3", "n_on_outline"]).assign(cell=c) for c in M.cell.unique()])
    M = M.merge(chk, on=["cell", "h3"], how="left"); fit = M.groupby("t").n_on_outline.agg(homes="size", alone=lambda v: (v == 1).mean(), pair=lambda v: (v == 2).mean(), row=lambda v: (v > 2).mean())
    print(f"{len(g):,} plots in {len(index)} squares; {len(T):,} homes with a unique sale match; {len(M):,} placed on their own plot")
    print(fit.round(2).rename(index=dict(enumerate(["detached", "semi", "terraced", "flat"]))).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:4])
