"""What a view is like, in one direction: how the watcher stands in the land, how land and water are arranged, what fills the foreground.

Rays every 3 degrees over the national 30 m ground and water grid and the 50 m building and woodland grid. Used two ways with the same code:
for rated photographs, from the camera along its own direction; for homes, from the upstairs window, held down by what the 1 m survey shows
standing within 250 m.
"""
import numpy as np
from numba import njit, prange

E0, N1, RES, GRES = 40000., 700000., 30., 50.
D = np.concatenate([np.arange(30, 600, 30), np.arange(600, 3000, 60), np.arange(3000, 10000, 175), np.arange(10000, 30001, 500)]).astype(np.float32)
LW = np.gradient(np.log(D)).astype(np.float32)                     # each sample counts by its share of log distance: near and far both matter
DROP = (D ** 2 * .87 / (2 * 6371000)).astype(np.float32)
SIN, COS = np.sin(np.radians(np.arange(0, 360, 3.))).astype(np.float32), np.cos(np.radians(np.arange(0, 360, 3.))).astype(np.float32)
RAY = ["up500", "up2k", "max500", "seen", "far", "sky", "ridges", "water", "opensea", "shore_near", "shore_far", "rise", "shore_log", "bare250", "built250", "built_seen", "wood250", "wood_seen", "height_sd", "look"]
COMMAND = ["stands_over_500", "stands_over_2k", "backed", "arms", "look_down", "clear_ahead"]
SHAPE = ["ridges", "far", "seen", "sky", "sky_varies", "height_sd", "water", "opensea", "shore_near", "shore_far", "rise", "shore_log", "sweep", "framed"]
FILL = ["built250", "built_seen", "wood250", "wood_seen"]
NAMES = COMMAND + SHAPE + FILL


@njit(fastmath=True)
def rays(x, y, eye, near, z, wb, built, wood, D, LW, DROP, SIN, COS, out):
    nd = len(D); ci = int((x - E0) / RES); ri = int((N1 - y) / RES); g = z[ri, ci] / 10.; top0 = g + eye
    for k in range(120):
        prev = -9.; nr = np.tan(np.radians(near[k])) if near[k] > -89 else -9.; up5 = up2 = 0.; n5 = n2 = 0; m5 = -999.; seen = 0.; wsum = 0.; far = 30.; ridges = 0; hidden = False; wseen = 0.; first = -1.; firstland = -1.; lastw = -9.; b250 = w250 = 0.; n250 = 0; bs = ws = 0.; hs = hh = hn = 0.; lk = ln = 0.; toph = -9.; lastwet = False
        for i in range(nd):
            d = D[i]; c = int((x + SIN[k] * d - E0) / RES); r = int((N1 - y - COS[k] * d) / RES)
            if c < 0 or r < 0 or c >= z.shape[1] or r >= z.shape[0]: break
            wet = wb[r, c] > 0; h = z[r, c] / 10.; gc = int((x + SIN[k] * d - E0) / GRES); gr = int((N1 - y - COS[k] * d) / GRES); B = built[gr, gc] / 200. if gr < built.shape[0] and gc < built.shape[1] else 0.; F = wood[gr, gc] / 200. if gr < wood.shape[0] and gc < wood.shape[1] else 0.
            if d <= 500: up5 += h - g; n5 += 1; m5 = max(m5, h - g)
            elif d <= 2000: up2 += h - g; n2 += 1
            if d <= 250: b250 += B; w250 += F; n250 += 1
            s = (h - top0 - DROP[i]) / d; wsum += LW[i]; vis = s >= prev - 1e-4
            if d > 250 and s < nr: vis = False
            if vis:
                if hidden and d > 150: ridges += 1
                hidden = False; seen += LW[i]; far = d; bs += B * LW[i]; ws += F * LW[i]
                if d <= 5000: hs += h; hh += h * h; hn += 1
                if d >= 60 and d <= 3000: lk += np.degrees(np.arctan(s)) * LW[i]; ln += LW[i]
                if wet:
                    wseen += LW[i]; lastw = s; lastwet = True
                    if first < 0: first = d
                else:
                    if first > 0 and firstland < 0 and d > 200: firstland = d
                    lastwet = False
            else: hidden = True
            if s > prev: prev = s
        sk = max(prev, nr); o = out[k]
        o[0] = up5 / max(n5, 1); o[1] = up2 / max(n2, 1); o[2] = m5; o[3] = seen / max(wsum, 1e-6); o[4] = np.log2(far); o[5] = np.degrees(np.arctan(sk)); o[6] = ridges; o[7] = wseen / max(wsum, 1e-6)
        o[8] = 1. if first > 0 and lastwet else 0.; o[9] = 1. if firstland > 0 and firstland <= 8000 else 0.; o[10] = 1. if firstland > 8000 else 0.; o[11] = np.degrees(np.arctan(sk)) - np.degrees(np.arctan(lastw)) if firstland > 0 else 0.
        o[12] = np.log2(firstland) if firstland > 0 else (15.5 if first > 0 else 0.); o[13] = 0.; o[14] = b250 / max(n250, 1); o[15] = bs; o[16] = w250 / max(n250, 1); o[17] = ws; o[18] = np.sqrt(max(hh / hn - (hs / hn) ** 2, 0.)) if hn > 1 else 0.; o[19] = lk / ln if ln > 0 else 0.


@njit(fastmath=True)
def sector(o, k0, f):
    """Gather the rays of a 60 degree view centred on ray k0 into the named measures."""
    a = np.zeros(20, np.float32)
    for j in range(-10, 11):
        q = o[(k0 + j) % 120]
        for c in range(20): a[c] += q[c] / 21.
    back = 0.; L = R = 0.
    for j in range(-15, 16): back += o[(k0 + 60 + j) % 120][2] / 31.
    for j in range(20, 38): R += o[(k0 + j) % 120][1] / 18.; L += o[(k0 - j) % 120][1] / 18.
    f[0] = -a[0]; f[1] = -a[1]; f[2] = back; f[3] = min(L, R); f[4] = -a[19]; n = 0
    for j in range(-10, 11): n += 1 if o[(k0 + j) % 120][2] < 1.5 else 0
    f[5] = n / 21.; f[6] = a[6]; f[7] = a[4]; f[8] = a[3]; f[9] = a[5]; m = v = 0.
    for j in range(-10, 11): v += (o[(k0 + j) % 120][5] - a[5]) ** 2 / 21.
    f[10] = np.sqrt(v); f[11] = a[18]; f[12] = a[7]; f[13] = a[8]; f[14] = a[9]; f[15] = a[10]; f[16] = a[11]; f[17] = a[12]; sw = 0.
    for j in range(-10, 10):
        u, w = o[(k0 + j) % 120][12], o[(k0 + j + 1) % 120][12]
        if u > 0 and w > 0: sw += min(abs(u - w), 2.)
    f[18] = sw; l = r = mid = 0.
    for j in range(4, 11): r += o[(k0 + j) % 120][9] / 7.; l += o[(k0 - j) % 120][9] / 7.
    for j in range(-3, 4): mid += max(o[(k0 + j) % 120][8], o[(k0 + j) % 120][10]) / 7.
    f[19] = min(l, r) * (.5 + .5 * mid); f[20] = a[14]; f[21] = a[15]; f[22] = a[16]; f[23] = a[17]


@njit(parallel=True, fastmath=True)
def views(x, y, eye, near, dirs, z, wb, built, wood, D, LW, DROP, SIN, COS):
    """Measures for each place and each of its directions: (places, directions, 24). dirs holds ray numbers (bearing / 3)."""
    n, m = dirs.shape; F = np.zeros((n, m, 24), np.float32)
    for i in prange(n):
        o = np.zeros((120, 20), np.float32); rays(x[i], y[i], eye[i], near[i], z, wb, built, wood, D, LW, DROP, SIN, COS, o)
        for j in range(m): sector(o, dirs[i, j], F[i, j])
    return F


def grids(mapgrid):
    g = np.load(mapgrid); return np.load("research/data/far30/far30_z.npy", mmap_mode="r"), np.load("research/data/far30/far30_wb.npy", mmap_mode="r"), g["built"], g["wood"]


def measure(x, y, eye, near, dirs, G):
    near = np.full((len(x), 120), -90., np.float32) if near is None else near.astype(np.float32)
    return views(np.asarray(x, np.float64), np.asarray(y, np.float64), np.asarray(eye, np.float32), near, np.asarray(dirs, np.int64) % 120, *G, D, LW, DROP, SIN, COS)
