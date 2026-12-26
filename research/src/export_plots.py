"""Plot boundaries for the homes map, one council at a time.

Reads a council's INSPIRE Index Polygons (HM Land Registry, Open Government Licence: the outline of every
registered freehold title) and writes:

  p/<tile>.json   10 km squares: ["p", m2, [lon, lat, dlon, dlat...]] for each plot, ["b", [...]] for each building
                  (OS OpenMap Local); coordinates are degrees x 1e6, delta-coded
  plots.json      the squares

The page finds a home's own plot itself: the smallest outline around the house (export_homes.py gives the position).

Usage: python research/src/export_plots.py <council.gml> <out_dir>
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely
from pyproj import Transformer

TO_LL = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)
TILE = 10000             # one version of the page may hold 512 files, so squares are not too small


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


def main(gml, out):
    out = Path(out); (out / "p").mkdir(parents=True, exist_ok=True)
    g = gpd.read_file(gml, columns=["INSPIREID"]).geometry.values
    g = np.asarray(g); m2 = shapely.area(g)
    b = shapely.total_bounds(g)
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

    json.dump({"tiles": index}, open(out / "plots.json", "w"), separators=(",", ":"))
    print(f"{len(g):,} plots in {len(index)} squares")


if __name__ == "__main__":
    main(*sys.argv[1:3])
