"""Exactly which ground, buildings, trees and water can be seen from one house's windows.

Every window is an eye point 1.6 m above the floor, looking only outwards from
its own wall. Lines are walked outwards metre by metre over the 1 m survey of
the surface (so hedges, trees and buildings block), with the Earth's curve and
normal refraction taken off. A square metre counts as seen if any window sees it.
"""
import numpy as np
from numba import njit

DROP = (1 - 0.13) / (2 * 6_371_000.0)             # metres below level, per metre squared


@njit(cache=True)
def _cast(z, seen, r0, c0, eye, normal, half, own, i0, i1):
    H, W = z.shape
    per = 2 * (H + W)
    for k in range(i0, i1):
        if k < W: r1, c1 = 0.0, k + .5
        elif k < W + H: r1, c1 = k - W + .5, W - .5
        elif k < 2 * W + H: r1, c1 = H - .5, k - W - H + .5
        else: r1, c1 = k - 2 * W - H + .5, 0.0
        dr, dc = r1 - r0, c1 - c0
        L = np.sqrt(dr * dr + dc * dc)
        if L < 2: continue
        az = np.degrees(np.arctan2(dc, -dr))
        if abs((az - normal + 180) % 360 - 180) > half: continue
        dr /= L; dc /= L
        best = -1e9; out = False
        for s in range(1, int(L)):
            r = int(r0 + dr * s); c = int(c0 + dc * s)
            if r < 0 or c < 0 or r >= H or c >= W: break
            if not out:
                if own[r, c] and s < 25: continue
                out = True
            t = (z[r, c] - s * s * DROP - eye) / s
            if t >= best:
                best = t; seen[r, c] = 1


def seen_from(z, windows, own, half=80.0):
    """windows: (row, col, eye height, bearing the window faces). Returns how many windows see each cell."""
    H, W = z.shape; n = np.zeros((H, W), "uint8")
    for r, c, e, b in windows:
        s = np.zeros((H, W), "uint8"); _cast(z, s, r, c, e, b, half, own, 0, 2 * (H + W)); n += s
    return n
