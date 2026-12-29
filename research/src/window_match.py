"""Finalists for like_this_house.py, measured properly: what each home's windows see, from the 1 m survey.

The national outlooks use one eye point per home, which a single tree can fool.
Here every finalist, and the chosen house itself, is measured the same way:
windows along all four walls of its mapped outline, on each floor, looking
outwards over the 1 m first-return surface, with 30 m terrain beyond the tile.

Usage: python window_match.py <rank.parquet> <tile .npy (cm)> <tile west> <tile north> <out.parquet> <x,y of the chosen house or -> [how many] [extra castles .csv]
"""
import sys

import numpy as np
import pandas as pd
import shapely
from numba import njit
from scipy.spatial import cKDTree

sys.path.insert(0, "research/src")
import far_national as FN  # noqa: E402
from like_this_house_rank import around  # noqa: E402

B = np.arange(0, 360, 3.0); DROP = .87 / (2 * 6_371_000)
S = np.concatenate([np.arange(1, 3000, 1.0), np.arange(3000, 30_000, 10.0)])


@njit(cache=True)
def _ray(z, x0, y1, sea, fz, fw, fx0, fy0, fres, e, n, eye, b, own_c, own_f, half_w, half_l, S):
    a = np.radians(b); dx, dy = np.sin(a), np.cos(a); run = -1e9; hi = -1e9; tb = -1e9; sb = 0.; far = 0.; out = False
    for s in S:
        E, N = e + dx * s, n + dy * s
        if not out and s < 30:
            u = E - own_c[0]; v = N - own_c[1]
            if abs(u * own_f[0] + v * own_f[1]) < half_l + .8 and abs(-u * own_f[1] + v * own_f[0]) < half_w + .8: continue
            out = True
        r, c = int(np.floor(y1 - N)), int(np.floor(E - x0)); w = False
        if 0 <= r < z.shape[0] and 0 <= c < z.shape[1]:
            h = z[r, c]; w = sea[r, c]
        else:
            r, c = int((fy0 - N) / fres), int((E - fx0) / fres)
            if not (0 <= r < fz.shape[0] and 0 <= c < fz.shape[1]): break
            w = fw[r, c] > 0; h = 0. if w else fz[r, c]
        t = (h - s * s * DROP - eye) / s
        if t >= run:
            run = t; far = s
            if w: hi = t
        if t > tb: tb = t; sb = s
    return hi, tb, sb, far


def main(rank, tile, x0, y1, out, me, top=60, extra=None):
    x0, y1 = float(x0), float(y1); r = pd.read_parquet(rank); z = np.load(tile).astype("float32") / 100; gap = z < -300
    H, W = z.shape; own = r[(r.x >= x0 + 30) & (r.x < x0 + W - 30) & (r.y > y1 - H + 30) & (r.y < y1 - 30) & (r.km_away.gt(10) if me == "-" else True)]
    if me != "-":
        X, Y = map(int, me.split(",")); own = own[(own.x == X) & (own.y == Y)]
    else:
        best = own[["like0", "like1"]].max(axis=1); own = own.loc[best.nlargest(int(top)).index]
    cx, cy = x0 + W / 2, y1 - H / 2; fz, fw, fx0, fy0, fres = FN.window(cx, cy); fz = fz.astype("float32")
    from rasterio import features
    from rasterio.transform import from_origin
    cells = {f"{int(a // 10_000)}_{int(b // 10_000)}" for a in (x0, x0 + W - 1) for b in (y1 - H, y1 - 1)}
    geo = [g for c in cells for g in around(c, "TidalWater", 0)]
    sea = features.rasterize(((g, 1) for g in geo), out_shape=z.shape, transform=from_origin(x0, y1, 1, 1), fill=0).astype(bool) & (z < 3)
    rr, cc = np.nonzero(gap); z[rr, cc] = fz[np.clip(((fy0 - (y1 - rr - .5)) / fres).astype(int), 0, fz.shape[0] - 1), np.clip(((x0 + cc + .5 - fx0) / fres).astype(int), 0, fz.shape[1] - 1)]
    z[sea] = 0
    lm = pd.read_parquet("research/data/landmarks/national_landmarks.parquet"); lm = lm[lm.kind == "castle"]
    if extra:                                                          # forts the landmark file lacks: name,e,n,top_m
        lm = pd.concat([lm, pd.read_csv(extra)], ignore_index=True)
    pos = pd.read_parquet("research/data/ew_positions.parquet", columns=["x", "y"]); pos = pos[(np.abs(pos.x - cx) < 9500) & (np.abs(pos.y - cy) < 9500)].to_numpy(float); tree = cKDTree(pos)
    rows = []
    for i, h in own.iterrows():
        bl = around(h.file, "Building", 0); p = shapely.Point(h.e, h.n); d = shapely.distance(bl, p); g = bl[d.argmin()]
        q = np.array(shapely.minimum_rotated_rectangle(g).exterior.coords)[:4]; c = q.mean(0); f = q[1] - q[0]; L = np.hypot(*f); f = f / L; wd = np.hypot(*(q[2] - q[1]))
        eyes = [h.ground + 1.6] + ([h.ground + 4.3] if h.storeys > 1 else [])
        win = []
        for s_, along, half, other in ((f, np.array([-f[1], f[0]]), L / 2, wd), (-f, np.array([-f[1], f[0]]), L / 2, wd), (np.array([-f[1], f[0]]), f, wd / 2, L), (np.array([f[1], -f[0]]), f, wd / 2, L)):
            for k in (-.35, 0, .35):
                w = c + s_ * (half + .4) + along * k * other; win += [(w[0], w[1], e_, np.degrees(np.arctan2(s_[0], s_[1])) % 360) for e_ in eyes]
        P = np.zeros((120, 5))                                         # water, open sea, land across water, furthest, lowest skyline
        P[:, 4] = 90
        for e, n, eye, face in win:
            for k, b in enumerate(B):
                if abs((b - face + 180) % 360 - 180) > 80: continue
                hi, tb, sb, far = _ray(z, x0, y1, sea, fz, fw, fx0, fy0, fres, e, n, eye, b, c, f, wd / 2, L / 2, S)
                P[k, 3] = max(P[k, 3], far); P[k, 4] = min(P[k, 4], np.degrees(np.arctan(tb)))
                if hi < -1e8: continue
                hi, tb = np.degrees(np.arctan(hi)), np.degrees(np.arctan(tb)); P[k, 0] = 1
                if hi >= tb - .12: P[k, 1] = 1
                elif sb > 800: P[k, 2] = 1
        water, sea_, across = P[:, 0] > 0, P[:, 1] > 0, (P[:, 2] > 0) & (P[:, 1] == 0); a = np.radians(B[water])
        v = pos[tree.query_ball_point((h.e, h.n), 6000)] - (h.e, h.n); D = np.hypot(*v.T); k = np.round(np.degrees(np.arctan2(v[:, 0], v[:, 1])) % 360 / 3).astype(int) % 120
        cas, cas_m = "", np.nan
        for _, m in lm[(np.hypot(lm.e - h.e, lm.n - h.n) < 1500)].iterrows():
            dist = np.hypot(m.e - h.e, m.n - h.n); br = np.degrees(np.arctan2(m.e - h.e, m.n - h.n)) % 360
            mr, mc = int(y1 - m.n), int(m.e - x0); near = sea[max(mr - 200, 0):mr + 200, max(mc - 200, 0):mc + 200] if 0 <= mr < H and 0 <= mc < W else np.zeros((1, 1), bool)
            if not near.any(): continue
            for e, n, eye, face in win:
                if abs((br - face + 180) % 360 - 180) > 80: continue
                b = np.degrees(np.arctan2(m.e - e, m.n - n)) % 360; dd = np.hypot(m.e - e, m.n - n)
                _, tb, _, _ = _ray(z, x0, y1, sea, fz, fw, fx0, fy0, fres, e, n, eye, b, c, f, wd / 2, L / 2, S[S < max(dd - 25, 2)])
                if (m.top_m - eye) / dd > tb and not (cas_m <= dist): cas, cas_m = m["name"], dist
        rows.append(dict(i=i, w_water=water.mean(), w_sea=sea_.mean(), w_across=across.mean(), w_faces=np.degrees(np.arctan2(np.sin(a).sum(), np.cos(a).sum())) % 360,
                         w_open=(P[:, 4] < 2).mean(), w_far_km=P[:, 3].max() / 1000, w_town=int(((D > 700) & (D < 6000) & across[k]).sum()), w_cas=cas, w_cas_m=cas_m,
                         rays="".join("s" if s_ else "a" if x else "w" if w else "." for w, s_, x in zip(water, sea_, across))))
    o = own.drop(columns=[c for c in own if c.startswith("d")] + ["rays"]).join(pd.DataFrame(rows).set_index("i")); o.to_parquet(out)
    print(o[["postcode", "x", "y", "like0", "like1", "water", "w_water", "w_sea", "w_across", "w_faces", "w_open", "w_far_km", "w_town", "w_cas", "w_cas_m"]].head(8).round(2).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
