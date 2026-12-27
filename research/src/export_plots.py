"""Plot boundaries for the homes map, council by council.

HM Land Registry publishes the outline of every registered freehold title as INSPIRE Index Polygons (Open Government
Licence), one zip a council. Each council is added once and kept beside the other data; the map's files are then built
from every council held:

    python research/src/export_plots.py add <Council_Name> [...]     download and keep, under the name the Land Registry uses
                                                                     (Bristol_City_Council, Somerset_Council)
    python research/src/export_plots.py <out_dir>                    writes p/<block>.bin and plots.json

p/<block>.bin is gzip over one run of variable-length whole numbers (7 bits a byte, signed ones zigzag): how many plots
and buildings; each plot's points, then each plot's area in m2; the plots' corners, each as the step from the corner
before (degrees / 500,000); then the buildings (OS OpenMap Local) the same way, without areas. Blocks are up to 64 km across where
there is little to draw and down to 2 km in cities, so that each is about a megabyte or less and there are few of them: one
version of the page may hold 512 files. plots.json lists the blocks and the councils.

The page finds a home's own plot itself: the smallest outline around the house (export_homes.py gives the position).
"""
import gzip
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely
from pyproj import Transformer

HELD = Path("research/data/inspire")
URL = "https://use-land-property-data.service.gov.uk/datasets/inspire/download/{}.zip"
TO_LL = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)
UNIT, BIG, SMALL, FULL = 500_000, 64_000, 2_000, 450_000      # steps in a degree; block sizes in metres; points in a full block


def add(council):
    HELD.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        z = f"{d}/c.zip"
        subprocess.run(["curl", "-sS", "--fail", "-L", "--max-redirs", "5", "-c", f"{d}/jar", "-b", f"{d}/jar", "-A", "research-client/1.0", "-o", z, URL.format(council)], check=True)
        assert zipfile.is_zipfile(z), f"no file called {council}"
        zipfile.ZipFile(z).extract("Land_Registry_Cadastral_Parcels.gml", d)
        g = gpd.read_file(f"{d}/Land_Registry_Cadastral_Parcels.gml", columns=["INSPIREID"])
    gpd.GeoDataFrame({"id": g.INSPIREID.astype("int64")}, geometry=g.geometry.values, crs=27700).to_parquet(HELD / f"{council}.parquet"); print(f"{council}: {len(g):,} plots")


def packed(a, signed=False):
    """Whole numbers as bytes, seven bits at a time, smallest first."""
    a = np.asarray(a, "int64"); z = ((a << 1) ^ (a >> 63) if signed else a).astype("uint64"); n = np.ones(len(z), int)
    for k in range(1, 5):
        n += z >= np.uint64(1 << 7 * k)
    out = np.zeros(n.sum(), "uint8"); at = np.cumsum(n) - n
    for k in range(5):
        m = n > k; out[at[m] + k] = ((z[m] >> np.uint64(7 * k)) & np.uint64(127)).astype("uint8") | np.where(n[m] > k + 1, 128, 0).astype("uint8")
    return out.tobytes()


class Shapes:
    """Outer rings, simplified to 25 cm, as whole steps of a degree; neighbours are kept together so that the steps are small."""
    def __init__(self, g):
        self.mid = shapely.get_coordinates(shapely.point_on_surface(g)); r = shapely.get_exterior_ring(shapely.simplify(g, .25))
        xy, i = shapely.get_coordinates(r, return_index=True); last = np.r_[i[1:] != i[:-1], True]; lo, la = TO_LL.transform(xy[:, 0], xy[:, 1])
        self.q = np.round(np.column_stack([lo, la])[~last] * UNIT).astype("int64"); self.n = np.bincount(i[~last], minlength=len(g)); self.at = np.cumsum(self.n) - self.n

    def take(self, k):
        k = k[np.lexsort((self.mid[k, 0] // 100, self.mid[k, 1] // 100))]; n = self.n[k]
        j = np.repeat(self.at[k], n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n); q = self.q[j]
        return k, n, np.diff(q, axis=0, prepend=np.zeros((1, 2), "int64")).ravel()


def buildings(mid):
    """Every building within a kilometre or so of a plot."""
    km = {(int(x) + a, int(y) + b) for x, y in np.unique(mid // 1000, axis=0) for a in (-1, 0, 1) for b in (-1, 0, 1)}; out = []
    for cx, cy in sorted({(x // 10, y // 10) for x, y in km}):
        for f in Path(f"research/data/osmap/cells/{cx}_{cy}").glob("Building_*.parquet"):
            B = np.asarray(shapely.get_parts(gpd.read_parquet(f).geometry.values)); m = shapely.get_coordinates(shapely.centroid(B))
            k = (m // 10000 == [cx, cy]).all(1); B, m = B[k], (m[k] // 1000).astype(int)              # cells overlap: each building once
            out.append(B[[(x, y) in km for x, y in m.tolist()]] if len(B) else B)
    return np.concatenate(out)


def main(out):
    out = Path(out); (out / "p").mkdir(parents=True, exist_ok=True); held = sorted(HELD.glob("*.parquet"))
    g = np.concatenate([np.asarray(gpd.read_parquet(f).geometry.values) for f in held]); m2 = np.round(shapely.area(g)).astype("int64")
    P, B = Shapes(g), Shapes(buildings(shapely.get_coordinates(shapely.point_on_surface(g)))); index, names = [], set()

    def block(x, y, w, h, p, b):
        if len(p) == 0:
            return
        if P.n[p].sum() + B.n[b].sum() > FULL and max(w, h) > SMALL:      # halved across its longer side until it is small enough
            c, m = (0, x + w // 2) if w >= h else (1, y + h // 2); lp, lb = P.mid[p, c] < m, B.mid[b, c] < m
            if c == 0:
                block(x, y, w // 2, h, p[lp], b[lb]); block(m, y, w // 2, h, p[~lp], b[~lb])
            else:
                block(x, y, w, h // 2, p[lp], b[lb]); block(x, m, w, h // 2, p[~lp], b[~lb])
            return
        k, n, d = P.take(p); _, nb, db = B.take(b); name = f"{x // 1000}_{y // 1000}_{w // 1000}"; names.add(name + ".bin")
        body = packed([len(n), len(nb)]) + packed(n) + packed(m2[k]) + packed(d, True) + packed(nb) + packed(db, True)
        (out / "p" / f"{name}.bin").write_bytes(gzip.compress(body, 9, mtime=0))
        lo, la = TO_LL.transform([x, x + w, x, x + w], [y, y, y + h, y + h]); index.append([name, *[round(float(v), 5) for v in (min(la), min(lo), max(la), max(lo))]])

    tp, tb = (np.floor(S.mid / BIG).astype(int) for S in (P, B))
    for x, y in np.unique(tp, axis=0):
        block(int(x) * BIG, int(y) * BIG, BIG, BIG, np.flatnonzero((tp == [x, y]).all(1)), np.flatnonzero((tb == [x, y]).all(1)))
    for f in (out / "p").glob("*"):                                # nothing left from an earlier build
        if f.name not in names:
            f.unlink()
    json.dump({"tiles": index, "councils": [f.stem.replace("_", " ") for f in held], "plots": len(g)}, open(out / "plots.json", "w"), separators=(",", ":"))
    size = [f.stat().st_size for f in (out / "p").glob("*")]; print(f"{len(g):,} plots and {len(B.n):,} buildings in {len(index)} blocks, {sum(size) / 1e6:.1f} MB, largest {max(size) / 1e6:.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "add":
        for c in sys.argv[2:]:
            add(c)
    else:
        main(sys.argv[1])
