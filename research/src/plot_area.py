"""How big a plot each property stands on, for every council in England and Wales.

HM Land Registry's INSPIRE Index Polygons (Open Government Licence) give the outline of every registered freehold
title. For each council the file is read once, the smallest outline around each address point (OS Open UPRN) is found,
and only the figures are kept, not the outlines (those the map draws are kept by export_plots.py).

Writes research/data/plots/<Council>.parquet: uprn, m2 (the plot), n (address points on it), n_uprn (addresses on it).
A plot with several address points is a block of flats, a farm or an estate still in one title, not one home's garden.

    python research/src/plot_area.py research/src/inspire_councils.json [part of parts]      e.g. "0 2" and "1 2" to share the list between two runs
"""
import json
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely

from export_plots import HELD, URL

OUT = Path("research/data/plots")
KM = 1000


def outlines(council):
    if (HELD / f"{council}.parquet").exists():
        return np.asarray(gpd.read_parquet(HELD / f"{council}.parquet").geometry.values)
    with tempfile.TemporaryDirectory() as d:
        z = f"{d}/c.zip"
        for wait in (20, 90, 0):
            r = subprocess.run(["curl", "-sS", "--fail", "-L", "--max-redirs", "5", "--max-time", "600", "-c", f"{d}/jar", "-b", f"{d}/jar", "-A", "research-client/1.0", "-o", z, URL.format(council)])
            if r.returncode == 0 and zipfile.is_zipfile(z):
                break
            if not wait:
                raise RuntimeError(f"no file for {council}")
            time.sleep(wait)
        zipfile.ZipFile(z).extract("Land_Registry_Cadastral_Parcels.gml", d); Path(z).unlink()
        return np.asarray(gpd.read_file(f"{d}/Land_Registry_Cadastral_Parcels.gml", columns=["INSPIREID"]).geometry.values)


class Points:
    """Every address point, in order of the kilometre square it is in."""
    def __init__(self):
        t = pq.read_table("research/data/ew_positions.parquet", columns=["x", "y", "uprn", "n_uprn"])
        self.x, self.y, self.u, self.n = (t[c].to_numpy() for c in ("x", "y", "uprn", "n_uprn")); del t
        c = (self.x // KM).astype("int64") * 10000 + (self.y // KM).astype("int64"); o = np.argsort(c, kind="stable")
        self.x, self.y, self.u, self.n, self.c = self.x[o], self.y[o], self.u[o], self.n[o], c[o]

    def near(self, g):
        m = shapely.bounds(g) // KM; m = m[np.isfinite(m).all(1)].astype("int64"); small = (m[:, 2] - m[:, 0] < 40) & (m[:, 3] - m[:, 1] < 40); c = []
        for dx in range(int((m[small, 2] - m[small, 0]).max()) + 1):
            for dy in range(int((m[small, 3] - m[small, 1]).max()) + 1):
                k = small & (m[:, 0] + dx <= m[:, 2]) & (m[:, 1] + dy <= m[:, 3]); c.append(np.unique((m[k, 0] + dx) * 10000 + m[k, 1] + dy))
        c = np.unique(np.concatenate(c)); a, b = np.searchsorted(self.c, c), np.searchsorted(self.c, c, "right")
        return np.concatenate([np.arange(i, j) for i, j in zip(a, b)]) if len(c) else np.zeros(0, int)


def measure(g, P):
    i = P.near(g); a = shapely.area(g); t = shapely.STRtree(g); p, q = t.query(shapely.points(P.x[i], P.y[i]), predicate="within")
    d = pd.DataFrame({"p": p, "q": q, "a": a[q]}).sort_values(["p", "a"]).drop_duplicates("p"); n = np.bincount(d.q, minlength=len(g)); k = np.bincount(d.q, weights=P.n[i[d.p]], minlength=len(g))
    return pd.DataFrame({"uprn": P.u[i[d.p]].astype("int64"), "m2": d.a.to_numpy("float32"), "n": np.minimum(n[d.q], 30000).astype("int16"), "n_uprn": np.minimum(k[d.q], 30000).astype("int16")}), len(i)


def main(names, part=0, parts=1):
    OUT.mkdir(parents=True, exist_ok=True); todo = [c for c in names[part::parts] if not (OUT / f"{c}.parquet").exists()]; P = Points() if todo else None
    for c in todo:
        t = time.time()
        try:
            g = outlines(c)
        except Exception as e:                                       # noqa: BLE001  (left for the next run)
            print(f"{c}: NOT READ {e!r}", flush=True); continue
        d, near = measure(g, P); d.to_parquet(OUT / f"{c}.parquet", index=False)
        print(f"{c}: {len(g):,} plots, {len(d):,} address points on them, one point to a plot {(d.n == 1).mean():.0%}, middle plot {d.m2[d.n == 1].median():.0f} m2, {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main(json.load(open(sys.argv[1])), *map(int, sys.argv[2:4]))
