"""Turn a Fort House print file the way it fits the Photon Mono M7 Pro (223 x 126 x 230 mm): a quarter turn about Z, then 65 degrees about X.
The 228 mm side is longer than the plate, so the file never fits the way it opens, whatever the tilt. Checked against every corner of the turned file.
Usage: python print_ready.py <in.stl> <out.stl> [tilt]"""
import os
import sys

import numpy as np

T = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
PLATE = np.array([223.0, 126.0, 230.0])


def turn(tilt):
    q = np.radians(tilt); z = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float); x = np.array([[1, 0, 0], [0, np.cos(q), -np.sin(q)], [0, np.sin(q), np.cos(q)]])
    return x @ z


def main(src, out, tilt=65.0):
    n = (os.path.getsize(src) - 84) // 50; a = np.memmap(src, dtype=T, mode="r", offset=84, shape=(n,)); R = turn(tilt); lo = np.full(3, 1e9); hi = -lo; step = 400_000
    for i in range(0, n, step):
        v = a["v"][i:i + step].reshape(-1, 3).astype(float) @ R.T; lo = np.minimum(lo, v.min(0)); hi = np.maximum(hi, v.max(0))
    size = hi - lo; spare = PLATE - size; assert (spare > 0).all(), f"does not fit: {size.round(1)}"
    move = np.array([PLATE[0] / 2 - (lo[0] + hi[0]) / 2, PLATE[1] / 2 - (lo[1] + hi[1]) / 2, -lo[2]])
    with open(out, "wb") as f:
        f.write(b"Fort House, turned to fit 223 x 126 x 230 mm".ljust(80, b" ")); f.write(np.uint32(n).tobytes())
        for i in range(0, n, step):
            t = np.array(a[i:i + step]); t["v"] = (t["v"].reshape(-1, 3).astype(float) @ R.T + move).reshape(-1, 3, 3); t["n"] = t["n"].astype(float) @ R.T; f.write(t.tobytes())
    print(os.path.basename(out), n, "triangles; size", size.round(1), "spare", spare.round(1), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 65.0)
