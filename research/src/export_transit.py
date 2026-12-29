"""The public transport times for the page: pt.bin (where the places are) and ride/<k>.bin (minutes from every sector).

A destination is a postcode sector or a rail station. They are grouped with their neighbours so that a search needs one or two
small files. Each group's file holds, for each of its destinations, the minutes from every sector, one byte each, 255 for
"more than three hours". Sectors are in an order that keeps neighbours together, which packs far smaller.

  python research/src/export_transit.py research/outputs/site5"""
import gzip
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from export_roads import curve, planes
from road_speeds import D
from transit_times import blocks

GROUPS = 28                                                    # the published page may hold 512 files in all


def main(out):
    z = np.load(D + "pt.npz"); T, sec = z["T"], z["sector"]; n = len(sec); xy = np.column_stack([z["x"], z["y"]]); g = np.clip(np.round(xy / 20), 0, 65535).astype("uint16"); o = np.argsort(curve(g[:n, 0], g[:n, 1])); T = T[:, o]
    B = sorted((np.sort(b) for b in blocks(xy, -(-len(xy) // GROUPS) + 1)), key=lambda b: b[0]); d = Path(out) / "ride"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True); order = np.concatenate(B); total = 0
    for k, b in enumerate(B):
        b2 = b[np.argsort(curve(g[b, 0], g[b, 1]))]; order[sum(map(len, B[:k])):][:len(b2)] = b2; M = T[b2].astype("int16"); step = np.diff(M, axis=1, prepend=0).astype("int8").view("uint8")      # changes along the row: mostly small
        a, c = gzip.compress(T[b2].tobytes(), 9, mtime=0), gzip.compress(step.tobytes(), 9, mtime=0); raw = len(a) <= len(c); (d / f"{k}.bin").write_bytes(gzip.compress(bytes([0 if raw else 1]) + (T[b2].tobytes() if raw else step.tobytes()), 9, mtime=0)); total += (d / f"{k}.bin").stat().st_size
    head = dict(sectors=[str(s) for s in sec[o]], size=[len(b) for b in B], trains="timetable" if bool(z["real"]) else "2015")
    j = json.dumps(head, separators=(",", ":")).encode(); f = Path(out) / "pt.bin"; f.write_bytes(gzip.compress(j + b"\n" + planes(g[order, 0].copy()) + planes(g[order, 1].copy()), 9, mtime=0)); print(f"{len(xy):,} destinations in {len(B)} files, {total / 1e6:.1f} MB, and pt.bin {f.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main(sys.argv[1])
