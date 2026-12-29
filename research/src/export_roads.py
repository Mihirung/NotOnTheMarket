"""The road network for the page, in one small file: roads.bin (gzipped).

After a line of JSON saying what follows: each junction's place (20 m squares), whether a journey may start there, the links
(from, to as a step, hundredths of a minute) and each postcode sector's three points. web/template_v5.html works out the
quickest way from the place asked for to everywhere at once.

  python research/src/export_roads.py research/outputs/site5"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from road_speeds import D


def curve(x, y, bits=16):
    """Order along a space-filling curve, so that joined junctions have close numbers."""
    k = np.zeros(len(x), "int64"); x, y = x.astype("int64").copy(), y.astype("int64").copy(); s = 1 << (bits - 1)
    while s:
        rx, ry = ((x & s) > 0).astype("int64"), ((y & s) > 0).astype("int64"); k += s * s * ((3 * rx) ^ ry); f = ry == 0; g = f & (rx == 1); x[g] = s - 1 - (x[g] & (s - 1)); y[g] = s - 1 - (y[g] & (s - 1)); x[f], y[f] = y[f].copy(), x[f].copy(); s >>= 1
    return k


def planes(a):
    """The bytes of an array, all the first bytes and then all the second: it packs far smaller."""
    return a.view("uint8").reshape(len(a), a.dtype.itemsize).T.tobytes()


def main(out):
    c = np.load(D + "core.npz"); sp = json.load(open(D + "speeds.json")); x, y = (c["xy"][:, i] / 20 for i in (0, 1)); x, y = np.round(x).astype("uint16"), np.round(y).astype("uint16"); o = np.argsort(curve(x, y)); new = np.empty(len(o), "int32"); new[o] = np.arange(len(o), dtype="int32")
    a, b = new[c["a"]], new[c["b"]]; a, b = np.minimum(a, b), np.maximum(a, b); k = np.lexsort((b, a)); a, b, m = a[k], b[k], np.maximum(np.round(c["minutes"][k] * 100), 1).astype("uint16"); assert c["minutes"].max() < 655
    sec = c["sector"][::1]; at = new[c["at"]].reshape(-1, 3); names = sec.reshape(-1, 3)[:, 0]; assert (sec.reshape(-1, 3) == names[:, None]).all()
    deg = np.bincount(a, minlength=len(o)); assert deg.max() < 256
    head = dict(n=len(o), e=len(a), start=round(sp["start_min"], 2), sectors=[str(s) for s in names])
    body = planes(x[o]) + planes(y[o]) + c["kept"][o].astype("uint8").tobytes() + deg.astype("uint8").tobytes() + planes((b - a).astype("uint32")) + planes(m) + planes(at.astype("uint32").ravel())
    j = json.dumps(head, separators=(",", ":")).encode(); j += b" " * (-(len(j) + 1) % 4) + b"\n"; f = Path(out) / "roads.bin"; f.write_bytes(gzip.compress(j + body, 9, mtime=0)); print(f"roads.bin: {len(o):,} junctions, {len(a):,} links, {len(names):,} sectors, {f.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main(sys.argv[1])
