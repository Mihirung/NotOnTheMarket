"""The road network of England and Wales, from OS Open Roads (free, Open Government Licence), as plain arrays.

  python research/src/road_net.py load density     research/data/travel/oproad.zip -> net.npz, link_density.npy

Links keep their length, class and form; nodes their position on the National Grid. The Scottish tiles along the border are
kept so that journeys near it can cross."""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyogrio
import shapely

D = "research/data/travel/"
TILES = "NR NS NT NU NW NX NY NZ SD SE SH SJ SK SM SN SO SP SR SS ST SU SV SW SX SY SZ TA TF TG TL TM TQ TR TV".split()
CLASS = ["Motorway", "A Road", "B Road", "Classified Unnumbered", "Unclassified", "Not Classified", "Unknown"]
FUNC = ["Motorway", "A Road", "B Road", "Minor Road", "Local Road", "Local Access Road", "Restricted Local Access Road", "Secondary Access Road"]
FORM = ["Single Carriageway", "Dual Carriageway", "Collapsed Dual Carriageway", "Slip Road", "Roundabout", "Shared Use Carriageway", "Guided Busway"]
HEX = np.zeros(256, np.uint64)
for _i, _c in enumerate("0123456789ABCDEF"):
    HEX[ord(_c)] = _i; HEX[ord(_c.lower())] = _i


def key(ids):
    """The first 16 hex digits of each identifier as one number."""
    b = np.array(ids, dtype="S36").view(np.uint8).reshape(len(ids), 36); b = b[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 14, 15, 16, 17]]
    k = np.zeros(len(ids), np.uint64)
    for j in range(16):
        k = (k << np.uint64(4)) | HEX[b[:, j]]
    return k


def tile(t):
    p = f"/vsizip/{D}oproad.zip/data/{t}_"
    a = pyogrio.read_dataframe(p + "RoadLink.shp", read_geometry=False, columns=["class", "function", "formOfWay", "length", "startNode", "endNode", "roadNumber", "trunkRoad"])
    n = pyogrio.read_dataframe(p + "RoadNode.shp", columns=["identifier"])
    xy = shapely.get_coordinates(n.geometry.values)
    code = lambda s, names: pd.Categorical(s, categories=names).codes.astype("int8")  # noqa: E731
    return (key(a.startNode), key(a.endNode), a.length.to_numpy("int32"), code(a["class"], CLASS), code(a.function, FUNC), code(a.formOfWay, FORM),
            (a.trunkRoad == "true").to_numpy(), a.roadNumber.fillna("").astype(str).to_numpy(dtype="U8"), key(n.identifier), xy.round().astype("int32"))


def load():
    t = time.time()
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(tile, TILES))
    nk, first = np.unique(np.concatenate([r[8] for r in R]), return_index=True); xy = np.concatenate([r[9] for r in R])[first]
    s, e = np.concatenate([r[0] for r in R]), np.concatenate([r[1] for r in R])
    u, v = np.searchsorted(nk, s).clip(max=len(nk) - 1), np.searchsorted(nk, e).clip(max=len(nk) - 1)
    ok = (nk[u] == s) & (nk[v] == e) & (u != v)
    print(f"{len(s):,} links, {len(nk):,} junctions; left out (ends off the map, or a loop back to itself) {(~ok).sum():,}", flush=True)
    c = lambda i: np.concatenate([r[i] for r in R])[ok]  # noqa: E731
    np.savez(D + "net.npz", u=u[ok].astype("int32"), v=v[ok].astype("int32"), length=c(2), cls=c(3), func=c(4), form=c(5), trunk=c(6), number=c(7), xy=xy)
    print("saved", round(time.time() - t), "s")


def density():
    """How built up each road is: homes per square km over the 750 m around its middle -> link_density.npy"""
    from scipy.ndimage import uniform_filter
    z = np.load(D + "net.npz"); xy = z["xy"].astype("int64"); mid = (xy[z["u"]] + xy[z["v"]]) // 2; p = pd.read_parquet("research/data/ew_positions.parquet", columns=["x", "y"]); H = np.zeros((2700, 2700), "float32")
    np.add.at(H, (p.y.to_numpy() // 250, p.x.to_numpy() // 250), 1); d = (uniform_filter(H, 3) * 16)[(mid[:, 1] // 250).clip(0, 2699), (mid[:, 0] // 250).clip(0, 2699)]; np.save(D + "link_density.npy", d.astype("float32")); print("homes per sq km around a road:", np.percentile(d, [10, 50, 90]).round())


if __name__ == "__main__":
    for step in sys.argv[1:]: {"load": load, "density": density}[step]()
