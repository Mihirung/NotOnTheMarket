"""Drawable 360 degree views for every home a person can pick on the site: each home on the homes map that stands on its own house, and one home in every other postcode of England and Wales.

pick <dir> [chance]     who is in: <dir>/view_pick.npz (uprn, x, y, lat and lon x 100,000), cut into parts by latitude so that each fits one page
write <dir> <part> <out>
   <out>/v/<k>.bin      about 6,200 homes that stand together, gzipped: where each is (x and y less the corner, 3 bytes each; lat and lon less the corner, 3 bytes each), then the view a layer at a time, homes side by side:
                        heights 7 x 120 (bands hidden behind nearer ones left out), what stands there (two to a byte) 2 x 120, water from and to 2 x 120. view_draw.js paints it
   <out>/index.json     each file's box in both systems and how many homes it holds; the part's range of latitude
Measured facts about single homes: for private pages only, never the repo.
"""
import gzip
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import scene as S
from alike_pack import tight

C = "research/outputs/site5_cache/"; PARTS = 4; LEAF = 6200; EDGE = 60                 # homes within about 60 m of a cut are in both parts
T0 = time.time()
def say(*a): print(*a, round(time.time() - T0), "s", flush=True)


def _where(f):
    h = pq.read_table(f, columns=["uprn", "x", "y", "eye_up"]).to_pandas(); k = h.uprn.to_numpy("int64"); j = np.minimum(np.searchsorted(WANT, k), len(WANT) - 1); t = (WANT[j] == k) & h.eye_up.notna().to_numpy(); return k[t], h.x.to_numpy(float)[t], h.y.to_numpy(float)[t]


def pick(d, chance="0.043"):
    global WANT
    from pyproj import Transformer
    p = pq.read_table(C + "scored_all.parquet", columns=["p_year"]).column(0).to_numpy(); u = pq.read_table(C + "home_uprn.parquet", columns=["uprn"]).column(0).to_numpy(); own = u[(p > float(chance)) & (u > 0)].astype("int64"); g = pd.read_parquet(d + "/points.parquet", columns=["uprn"]); WANT = np.unique(np.concatenate([own, g.uprn.to_numpy("int64")]))
    with get_context("fork").Pool(2) as q: R = [r for r in q.imap_unordered(_where, S.cells(), chunksize=4)]
    k, x, y = (np.concatenate([r[i] for r in R]) for i in range(3)); i = np.unique(k, return_index=True)[1]; k, x, y = k[i], x[i], y[i]; lo, la = Transformer.from_crs(27700, 4326, always_xy=True).transform(x, y); la, lo = np.round(la * 1e5).astype(np.int32), np.round(lo * 1e5).astype(np.int32)
    cut = np.quantile(la, np.linspace(0, 1, PARTS + 1)).astype(int); cut[0], cut[-1] = 0, 9_000_000; np.savez(d + "/view_pick.npz", uprn=k, x=np.round(x).astype(np.int32), y=np.round(y).astype(np.int32), lat=la, lon=lo, cut=cut); say("homes", len(k), "of", len(WANT), "wanted; cuts", cut.tolist(), "each", [int(((la >= a) & (la < b)).sum()) for a, b in zip(cut, cut[1:])])


def leaves(x, y, m):
    """Split the homes into m files of equal size, always across the longer side, so that each holds neighbours."""
    o = []
    def go(i, m):
        if m == 1: o.append(i); return
        a = m // 2; v = x[i] if np.ptp(x[i]) >= np.ptp(y[i]) else y[i]; n = round(len(i) * a / m); q = np.argpartition(v, n); go(i[q[:n]], a); go(i[q[n:]], m - a)
    go(np.arange(len(x)), m); return o


def winding(x, y):
    a, b = (x - x.min()).astype(np.uint64), (y - y.min()).astype(np.uint64); z = np.zeros(len(a), np.uint64)
    for i in range(18): z |= ((a >> np.uint64(i)) & np.uint64(1)) << np.uint64(2 * i); z |= ((b >> np.uint64(i)) & np.uint64(1)) << np.uint64(2 * i + 1)
    return np.argsort(z, kind="stable")


def _views(f):
    import national_views as N
    k = pq.read_table(f, columns=["uprn", "eye_up"]).to_pandas(); e = k.eye_up.notna().to_numpy(); k = k.uprn.to_numpy("int64"); j = np.minimum(np.searchsorted(WANT, k), len(WANT) - 1); t = np.nonzero((WANT[j] == k) & e)[0]
    if not len(t): return None
    P = N.load_panos(S.NAT, N._cid(f.stem)); return j[t], tight(*(P["pu_" + q][t] for q in "acw"))


def three(v): v = v.astype(np.uint32); return np.stack([v >> 16, v >> 8 & 255, v & 255]).astype(np.uint8).tobytes()


def _put(a):
    k, i = a; P = PK; x, y, la, lo = (P[q][i] for q in ("x", "y", "lat", "lon")); b = [int(v) for v in (x.min(), y.min(), x.max(), y.max(), la.min(), lo.min(), la.max(), lo.max())]
    z = gzip.compress(three(x - b[0]) + three(y - b[1]) + three(la - b[4]) + three(lo - b[5]) + np.ascontiguousarray(V[i].transpose(1, 0, 2)).tobytes(), 9); (OUT / f"v/{k}.bin").write_bytes(z); return k, b + [len(i)], len(z)


def write(d, part, out):
    global WANT, V, PK, OUT
    OUT = Path(out); (OUT / "v").mkdir(parents=True, exist_ok=True); [q.unlink() for q in (OUT / "v").glob("*.bin")]; P = dict(np.load(d + "/view_pick.npz")); a, b = P["cut"][int(part)], P["cut"][int(part) + 1]; t = np.nonzero((P["lat"] >= a - EDGE) & (P["lat"] < b + EDGE))[0]; PK = {q: P[q][t] for q in ("uprn", "x", "y", "lat", "lon")}; WANT = PK["uprn"]; n = len(WANT); V = np.zeros((n, 11, 120), np.uint8); got = np.zeros(n, bool)
    sq = set(zip((PK["x"] // 10000).tolist(), (PK["y"] // 10000).tolist())); fs = [f for f in S.cells() if tuple(map(int, f.stem.split("_")[:2])) in sq]
    with get_context("fork").Pool(2) as q:
        for i, r in enumerate(q.imap_unordered(_views, fs, chunksize=1)):
            if r is not None: V[r[0]] = r[1]; got[r[0]] = True
            if i % 100 == 0: say("square", i, "of", len(fs))
    assert got.all(), f"{(~got).sum()} homes without a view"; m = min(500, max(1, round(n / LEAF))); L = [i[winding(PK["x"][i], PK["y"][i])] for i in leaves(PK["x"], PK["y"], m)]; box = [None] * m; tot = 0
    with get_context("fork").Pool(3) as q:
        for k, b_, z in q.imap_unordered(_put, list(enumerate(L)), chunksize=4): box[k] = b_; tot += z
    json.dump({"part": int(part), "lat": [int(a), int(b)], "homes": n, "box": box}, open(OUT / "index.json", "w"), separators=(",", ":")); say("part", part, "homes", n, "files", m, round(tot / 1e6, 1), "MB")


if __name__ == "__main__": {"pick": pick, "write": write}[sys.argv[1]](*sys.argv[2:])
