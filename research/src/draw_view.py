"""Draw what can be seen from a house, all the way round, from real surveys: the 1 m laser survey close by (roofs, trees and hedges as flown), OS buildings and woods out
to 8 km, the 30 m national grid to 45 km, and the European Space Agency's cloud-free satellite picture for the colours of fields, woods, sand and heath.
Every house is drawn the same way: true proportions, high tide, the same haze, and the sun over the viewer's shoulder, so any difference is in the place.

Usage: python draw_view.py <homes.json> <folder with fine/> <out folder> [key ...]      writes <key>.webp (360 degrees from north) and <key>.json (what is in sight)
Satellite colours: (c) ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021), CC BY 4.0. Survey: Environment Agency; maps: Ordnance Survey, both OGL.
"""
import glob
import json
import os
import sys
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import scipy.ndimage as ndi
import shapely
from numba import njit, prange
from PIL import Image
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT

OSM = "research/data/osmap/cells"; SAT = "/vsicurl/https://esa-worldcover-s2.s3.eu-central-1.amazonaws.com/rgbnir/2021/{b}/ESA_WorldCover_10m_2021_v200_{t}_S2RGBNIR.tif"
R1, R5, FAR = 1400, 8000, 45_000.0
UP, DOWN, PX, SS = 9.0, -17.0, 0.05, 2                 # degrees above and below the horizon, degrees a pixel, drawn this many times finer first
GRASS, WATER, BUILT, TREE, ROAD, SAND = range(6)


def layers(x, y, r, names):
    got = []
    for a in range(int((x - r) // 10000), int((x + r) // 10000) + 1):
        for b in range(int((y - r) // 10000), int((y + r) // 10000) + 1):
            for nm in names: got += [gpd.read_parquet(p).cx[x - r:x + r, y - r:y + r].geometry for p in glob.glob(f"{OSM}/{a}_{b}/{nm}_*.parquet")]
    return pd.concat(got) if got and sum(map(len, got)) else gpd.GeoSeries([])


def burn(shapes, x, y, r, res, ids=False, touch=False):
    n = int(2 * r / res); g = [(s, (k % 65000) + 1 if ids else 1) for k, s in enumerate(shapes) if s is not None and not s.is_empty]
    return rasterize(g, (n, n), transform=from_origin(x - r, y + r, res, res), dtype="uint16" if ids else "uint8", all_touched=touch) if g else np.zeros((n, n), "uint16" if ids else "uint8")


def satellite(x, y, r, res):
    """Red, green, blue and near infra-red as the satellite saw them, on a square grid round the house."""
    from pyproj import Transformer
    n = int(2 * r / res); out = np.zeros((4, n, n), "float32"); tr = from_origin(x - r, y + r, res, res); T = Transformer.from_crs(27700, 4326, always_xy=True)
    lo, la = T.transform([x - r, x + r, x - r, x + r], [y - r, y - r, y + r, y + r])
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="5"):
        for i in range(int(np.floor(min(la))), int(np.floor(max(la))) + 1):
            for j in range(int(np.floor(min(lo))), int(np.floor(max(lo))) + 1):
                t = f"N{i:02d}{'W' if j < 0 else 'E'}{abs(j):03d}"; b = f"N{i:02d}"
                try:
                    with rasterio.open(SAT.format(b=b, t=t)) as s, WarpedVRT(s, crs="EPSG:27700", transform=tr, width=n, height=n, resampling=Resampling.bilinear if res <= 12 else Resampling.average, nodata=0) as v: a = v.read().astype("float32")
                except rasterio.errors.RasterioIOError: continue                                          # open sea has no tile
                out = np.where(out > 0, out, a)
    return out


def sunlit(z, res, sun, alt=34.0):
    gy, gx = np.gradient(z, res); k = np.cos(np.radians(alt)); l = np.array([np.sin(np.radians(sun)) * k, np.cos(np.radians(sun)) * k, np.sin(np.radians(alt))]); n = np.sqrt(gx * gx + gy * gy + 1)
    return np.clip(.46 + .72 * np.maximum((-gx * l[0] + gy * l[1] + l[2]) / n, 0), .3, 1.25).astype("float32")


def colours(sat):
    """A natural picture from the satellite's readings, a little brighter and greener than the raw one."""
    c = np.clip(sat[:3] / 10000 * np.array([4.3, 4.1, 4.3])[:, None, None] - .03, .002, 1) ** (1 / 1.75); m = c.mean(0); return np.clip(m + (c - m) * 1.18, 0, 1).astype("float32")


def setting(h, V):
    x, y = h["x"], h["y"]; sun = (h["look"] + 135) % 360; x, y = float(int(x)), float(int(y)); Z = np.load("research/data/far30/far30_z.npy", mmap_mode="r"); WB = np.load("research/data/far30/far30_wb.npy", mmap_mode="r")
    k = int(FAR / 30) + 2; ci, ri = int((x - 40000) / 30), int((700000 - y) / 30); n = 2 * k; zc = np.zeros((n, n), "float32"); wc = np.ones((n, n), "uint8"); r0, c0 = max(ri - k, 0), max(ci - k, 0); r1, c1 = min(ri + k, Z.shape[0]), min(ci + k, Z.shape[1])
    zc[r0 - ri + k:r1 - ri + k, c0 - ci + k:c1 - ci + k] = Z[r0:r1, c0:c1] / 10.; wc[r0 - ri + k:r1 - ri + k, c0 - ci + k:c1 - ci + k] = WB[r0:r1, c0:c1] > 0; oc = (40000 + (ci - k) * 30., 700000 - (ri - k) * 30.)
    tide = h.get("tide", 1.7)
    # the middle ground, 5 m
    nb = int(2 * R5 / 5); g = (np.arange(nb) + .5) * 5; yy, xx = np.meshgrid(y + R5 - g, x - R5 + g, indexing="ij"); zb = ndi.map_coordinates(zc, [(oc[1] - yy) / 30 - .5, (xx - oc[0]) / 30 - .5], order=1).astype("float32"); flown = np.zeros((nb, nb), bool)
    for f in glob.glob(f"{V}/fine/fz5_*.npy"):
        e, nn = map(int, os.path.basename(f)[:-4].split("_")[1:]); a = np.load(f, mmap_mode="r"); cx, cy = int(round((e - (x - R5)) / 5)), int(round(((y + R5) - (nn + 5000)) / 5)); ys, xs = slice(max(cy, 0), min(cy + 1000, nb)), slice(max(cx, 0), min(cx + 1000, nb))
        if ys.stop > ys.start and xs.stop > xs.start:
            w = a[ys.start - cy:ys.stop - cy, xs.start - cx:xs.stop - cx] / 10.; ok = w > -50; zb[ys, xs] = np.where(ok, w, zb[ys, xs]); flown[ys, xs] = ok
    bld, big, wood, sea, shore, lake, road = (layers(x, y, R5, q) for q in (("Building", "ImportantBuilding"), ("ImportantBuilding",), ("Woodland",), ("TidalWater",), ("Foreshore",), ("SurfaceWater_Area",), ("Road",)))
    bb, wd, se, sh, la = (burn(s, x, y, R5, 5) > 0 for s in (bld, wood, sea, shore, lake)); satb = np.stack([ndi.zoom(q, 2, order=1) for q in satellite(x, y, R5, 10)]); cb = np.zeros((nb, nb), "uint8")
    cb[wd] = TREE; cb[bb] = BUILT; cb[sh] = np.where(zb < tide, WATER, SAND)[sh]; cb[sh & ~flown] = WATER; cb[se | la] = WATER; raw = ~flown & ~(cb == WATER); rng = np.random.default_rng(3)
    zb += np.where(raw & bb, 6.5, 0) + np.where(raw & wd & ~bb, 9 + 2.5 * ndi.gaussian_filter(rng.standard_normal((nb, nb)).astype("float32"), 1.2) * 2.4, 0); zb[se | (cb == WATER) & sh] = tide; colb = colours(satb)
    # close by, 1 m
    na = 2 * R1; w = np.load(f"{V}/fine/fz1_{h['key']}.npy"); ok = w > -32768; za = w / 20.; yf, xf = np.meshgrid(y + R1 - np.arange(na) - .5, x - R1 + np.arange(na) + .5, indexing="ij"); za = np.where(ok, za, np.maximum(ndi.map_coordinates(zb, [(y + R5 - yf) / 5 - .5, (xf - x + R5) / 5 - .5], order=1), tide)).astype("float32"); near = lambda s: s[s.intersects(shapely.box(x - R1, y - R1, x + R1, y + R1))] if len(s) else s
    ida = burn(near(bld), x, y, R1, 1, ids=True); stone = burn(near(big), x, y, R1, 1) > 0; wa, sa, fa, lk = (burn(near(s), x, y, R1, 1) > 0 for s in (wood, sea, shore, lake)); rd = burn(near(road).buffer(2.6), x, y, R1, 1) > 0
    low = ndi.grey_opening(za, 25); up = za - low; m3 = ndi.uniform_filter(za, 3); rough = np.sqrt(np.maximum(ndi.uniform_filter(za * za, 3) - m3 * m3, 0)); wide = za - ndi.grey_opening(ndi.uniform_filter(za[::2, ::2], 2), 31).repeat(2, 0).repeat(2, 1); up = np.where((wide > 2.5) & (ndi.median_filter(rough, 3) > .4), np.maximum(up, wide), up); ca = np.zeros((na, na), "uint8"); ca[rd] = ROAD; ca[(up > 1.1) | (wa & (za - ndi.minimum_filter(za, 41) > 3))] = TREE; ca[ndi.binary_dilation((ca == TREE) & (up > 2), np.ones((3, 3))) ] = TREE; ca[ida > 0] = BUILT; ca[fa & (ca != BUILT)] = np.where(za < tide, WATER, SAND)[fa & (ca != BUILT)]; ca[sa | (~ok & (za <= tide + .1))] = WATER; ca[lk & (up < 1)] = WATER
    za[(ca == WATER) & ~lk] = tide
    solid = ida > 0; shape = ndi.grey_closing(ndi.median_filter(za, 3), 5); za = np.where(solid, np.maximum(shape, ndi.maximum_filter(np.where(solid, za, -99), 3) - 1.2), za).astype("float32")     # square off roofs blurred by 1 m samples
    # the house itself and the metres round its walls are where the viewer stands, so they are taken down to the ground
    c = R1; own = ida[c - 12:c + 13, c - 12:c + 13]; q, m = np.unique(own[own > 0], return_counts=True); mid = ida[c, c] or (q[m.argmax()] if len(q) else 0); me = np.zeros((na, na), bool)
    if mid: me = ndi.binary_dilation(ida == mid, iterations=3)
    me[c - 4:c + 5, c - 4:c + 5] = True; lump, k_ = ndi.label((za - h["ground"] > 1.2) & ~me & (np.hypot(*np.mgrid[-c:na - c, -c:na - c]) < 30)); size = np.bincount(lump.ravel()); touch = np.unique(lump[ndi.binary_dilation(me)])      # porches, conservatories and eaves that the map leaves off
    for t_ in touch[touch > 0]: me |= (lump == t_) & (size[t_] < 40)
    roof = float(np.percentile(za[ida == mid], 90) - h["ground"]) if mid else 0.; za[me] = np.minimum(za[me], h["ground"]); ca[me] = GRASS; cola = np.stack([ndi.map_coordinates(q, [(np.arange(na) + .5) / 5 + (R5 - R1) / 5 - .5] * 0 or np.meshgrid((np.arange(na) + .5) / 5 + (R5 - R1) / 5 - .5, (np.arange(na) + .5) / 5 + (R5 - R1) / 5 - .5, indexing="ij"), order=1) for q in colb])
    # far off, 30 m, coloured at 60 m
    sc = satellite(oc[0] + k * 30., oc[1] - k * 30., k * 30., 60); colc = colours(sc)
    sh3 = [sunlit(ndi.gaussian_filter(za, .6), 1, sun), sunlit(zb, 5, sun), sunlit(zc, 30 / 2.2, sun)]
    ida = np.where(stone & solid, 65535, ida).astype("uint16")
    return dict(x=x, y=y, oc=oc, tide=tide, roof=roof, A=(za, ca, cola.astype("float32"), sh3[0], ida), B=(zb, cb, colb, sh3[1]), C=(zc, wc, colc, sh3[2]))


@njit(fastmath=True)
def h2(i, j):
    n = (i * 374761393 + j * 668265263) & 0xFFFFFFFF; n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF; return ((n ^ (n >> 16)) & 0xFFFF) / 65535.


@njit(fastmath=True)
def vn(u, v):
    i, j = int(np.floor(u)), int(np.floor(v)); a, b = u - i, v - j; a, b = a * a * (3 - 2 * a), b * b * (3 - 2 * b); return (h2(i, j) * (1 - a) + h2(i + 1, j) * a) * (1 - b) + (h2(i, j + 1) * (1 - a) + h2(i + 1, j + 1) * a) * b


@njit(fastmath=True)
def bil(z, r, c):
    i, j = int(r), int(c); a, b = r - i, c - j; i1, j1 = min(i + 1, z.shape[0] - 1), min(j + 1, z.shape[1] - 1); return (z[i, j] * (1 - a) + z[i1, j] * a) * (1 - b) + (z[i, j1] * (1 - a) + z[i1, j1] * a) * b


ROOF = np.array([[.36, .38, .41], [.42, .43, .45], [.45, .41, .38], [.33, .34, .36], [.50, .42, .36]], "float32"); WALL = np.array([[.93, .91, .86], [.88, .85, .77], [.70, .67, .61], [.90, .90, .90], [.84, .78, .70]], "float32")


@njit(parallel=True, fastmath=True)
def draw(eye, x, y, za, ca, cola, sa, ida, zb, cb, colb, sb, zc, wc, colc, sc, ox, oy, tide, R1, R5, FAR, UP, DOWN, px, ROOF, WALL):
    W, H = int(round(360 / px)), int(round((UP - DOWN) / px)); img = np.zeros((H, W, 3), np.float32); dep = np.zeros((H, W), np.float32); sky = np.zeros(W, np.float32); kind = np.full((H, W), 255, np.uint8); K = (1 - .14) / (2 * 6371000.)
    for w in prange(W):
        th = np.radians((w + .5) * px); s, c = np.sin(th), np.cos(th); last = H; d = 2.5; bt = np.tan(np.radians(DOWN)); pc = -1; pid = -1; pz = 0.; top = bt
        while d < FAR and last > 0:
            X, Y = x + s * d, y + c * d; cls = 0; bid = 0
            if d < R1 * .985:
                r, q = y + R1 - Y - .5, X - x + R1 - .5; i, j = int(r + .5), int(q + .5)
                if ca[i, j] != 2: i, j = int(r + .5 + (vn(X * 1.9, Y * 1.9) - .5) * 1.3), int(q + .5 + (vn(X * 1.9 + 50, Y * 1.9) - .5) * 1.3)
                cls = ca[i, j] if ca[i, j] != 2 else ca[int(r + .5), int(q + .5)]; z = bil(za, r, q); near2 = max(ca[int(r), int(q)] == 2, ca[int(r) + 1, int(q)] == 2, ca[int(r), int(q) + 1] == 2, ca[int(r) + 1, int(q) + 1] == 2)
                if near2 and abs(z - za[int(r + .5), int(q + .5)]) > .7: i, j = int(r + .5), int(q + .5); z = za[i, j]; cls = ca[i, j]
                elif (cls == 0 or cls == 4) and abs(z - za[int(r + .5), int(q + .5)]) > .6: cls = 3
                cr, cg, cbb = cola[0, i, j], cola[1, i, j], cola[2, i, j]; L = sa[i, j]; bid = ida[i, j]
                if cls == 3: k = min(1., max(0., (d - 3) / 6)); z += k * ((vn(X / 1.1, Y / 1.1) - .5) * 1.5 + (vn(X / .4, Y / .4) - .5) * .7)
            elif d < R5 * .985:
                r, q = (y + R5 - Y) / 5 - .5, (X - x + R5) / 5 - .5; i, j = int(r + .5), int(q + .5); cls = cb[i, j]; z = bil(zb, r, q); cr, cg, cbb = colb[0, i, j], colb[1, i, j], colb[2, i, j]; L = sb[i, j]; bid = (i // 3) * 977 + j // 3
            else:
                r, q = (oy - Y) / 30 - .5, (X - ox) / 30 - .5; i, j = int(r + .5), int(q + .5)
                if i < 1 or j < 1 or i >= zc.shape[0] - 1 or j >= zc.shape[1] - 1: break
                z = bil(zc, r, q); cls = 1 if wc[i, j] else 7; i2, j2 = min(i // 2, colc.shape[1] - 1), min(j // 2, colc.shape[2] - 1); cr, cg, cbb = colc[0, i2, j2], colc[1, i2, j2], colc[2, i2, j2]; L = sc[i, j]
                if cls == 1 and z < 6: z = tide
            t = (z - eye) / d - d * K
            if t > top:
                row = int((UP - np.degrees(np.arctan(t))) / px); row = max(row, 0)
                if row < last:
                    hz = 1 - np.exp(-(d / 26000.) ** .9); g = vn(X / 1.7, Y / 1.7) - .5 if d < 260 else 0.; g2 = vn(X / 9, Y / 9) - .5
                    wall = cls == 2 and (pid != bid or pc != 2) and z - pz > 1.2
                    if cls == 1:
                        a = min(max(-t / .24, 0.), 1.) ** .62; n1 = vn(X / (4 + d * .02), Y / (4 + d * .02)) - .5; n2 = vn(X / (60 + d * .12), Y / (60 + d * .12)) - .5
                        R_, G_, B_ = .60 - .47 * a + .05 * n1 + .05 * n2, .735 - .385 * a + .05 * n1 + .05 * n2, .80 - .345 * a + .045 * n1 + .05 * n2; hz *= .55
                    elif cls == 2:
                        k = int(h2(bid, 7) * 4.999) if bid != 65535 else 2
                        if wall: m = .88 + .14 * h2(bid, i // 9 + j // 9); R_, G_, B_ = WALL[k, 0] * m, WALL[k, 1] * m, WALL[k, 2] * m
                        else: m = max(L, .62) * 1.12; R_, G_, B_ = ROOF[k, 0] * m, ROOF[k, 1] * m, ROOF[k, 2] * m
                    elif cls == 3:
                        v = .40 + .5 * L + .22 * g2; R_, G_, B_ = (.55 * .235 + .45 * cr * .72) * v, (.55 * .345 + .45 * cg * .80) * v, (.55 * .150 + .45 * cbb * .60) * v
                    elif cls == 4: R_, G_, B_ = .56 * L, .55 * L, .53 * L
                    elif cls == 5: R_, G_, B_ = (.5 * cr + .36) * L, (.5 * cg + .33) * L, (.5 * cbb + .26) * L
                    elif cls == 7: R_, G_, B_ = cr * 1.04 * L, cg * 1.04 * L, cbb * .98 * L
                    else: v = L * (1 + .30 * g + .12 * g2); R_, G_, B_ = (.55 * cr + .45 * .46) * v, (.55 * cg + .45 * .56) * v, (.55 * cbb + .45 * .27) * v
                    f0 = .70; f1 = .78; f2 = .86; span = last - row
                    for p in range(row, last):
                        sh = 1.
                        if cls == 3:
                            u = th * d; zp = np.tan(np.radians(UP - (p + .5) * px)) * d; f = d * px * .0175; sh = .44 + .36 * vn(u / 2.3, zp / 1.9)
                            sh += .42 * vn(u / max(.75, 3 * f), zp / max(.6, 3 * f) + 31) + .30 * vn(u / max(.24, 3 * f) + 7, zp / max(.19, 3 * f)) + .34 * vn(u / max(.085, 3 * f), zp / max(.07, 3 * f) + 5) + .30 * vn(u / max(.03, 2.5 * f) + 3, zp / max(.026, 2.5 * f))
                        elif cls == 0 and d < 90: f = d * px * .0175; sh = .88 + .24 * vn(th * d / max(.05, 2 * f), (p + w * .13) / 3.1)
                        elif wall: sh = 1 - .10 * (p - row) / span
                        img[p, w, 0] = R_ * sh * (1 - hz) + f0 * hz; img[p, w, 1] = G_ * sh * (1 - hz) + f1 * hz; img[p, w, 2] = B_ * sh * (1 - hz) + f2 * hz; dep[p, w] = d; kind[p, w] = cls
                    last = row
                top = t
            pc = cls; pid = bid; pz = z; d += max(.12, min(.3, d * .004), d * .0011)
        sky[w] = last
        for p in range(0, last):
            e = UP - (p + .5) * px; a = min(max(e / 24 + .02, 0.), 1.) ** .7; u = (w * px) / 11.; cl = max(0., vn(u, e / 1.5 + 9) * .55 + vn(u * 2.7, e / .62 + 3) * .30 + vn(u * 7, e / .3) * .15 - .52) * 1.5 * min(1., max(0., e / 2.5)); wf = min(1., min(w * px, 360 - w * px) / 8); cl *= wf
            img[p, w, 0] = (.83 - .40 * a) * (1 - cl) + .97 * cl; img[p, w, 1] = (.89 - .26 * a) * (1 - cl) + .975 * cl; img[p, w, 2] = (.935 - .11 * a) * (1 - cl) + .98 * cl
    return img, dep, sky, kind


def in_sight(h, S, dep, px, tide):
    """Named places with a line of sight: the drawn picture must be at least as far away as the place where its top would stand."""
    L = pd.read_parquet("research/data/landmarks/national_landmarks.parquet"); d = np.hypot(L.e - S["x"], L.n - S["y"]); L = L[(d > 150) & (d < 40000)].assign(d=d); zc, oc = S["C"][0], S["oc"]; out = []
    for r in L.itertuples():
        i, j = int((oc[1] - r.n) / 30), int((r.e - oc[0]) / 30)
        if not (1 <= i < zc.shape[0] - 1 and 1 <= j < zc.shape[1] - 1): continue
        z = zc[i - 1:i + 2, j - 1:j + 2].max() + {"lighthouse": 12, "church": 12, "castle": 8, "cathedral": 30, "tower": 15}.get(r.kind, 1); az = np.degrees(np.arctan2(r.e - S["x"], r.n - S["y"])) % 360; e = np.degrees(np.arctan((z - h["eye"]) / r.d - r.d * .86 / (2 * 6371000)))
        w, p = int(az / px) % dep.shape[1], int((UP - e) / px)
        if not 2 <= p < dep.shape[0] - 1: continue
        near = dep[max(p - 3, 0):p + 8, max(w - 3, 0):w + 4]; seen = near[near > 0]
        if len(seen) and (np.abs(seen - r.d) < max(70, r.d * .05)).mean() > .15: out.append(dict(name=r.name, kind=r.kind, az=round(float(az), 2), el=round(float(e), 2), km=round(r.d / 1000, 2)))
    return out


def facts(h, dep, kind, sky, px):
    """The half turn either side of the way the house looks: how much is open, how much has water, and how far off the land across the water is."""
    W = dep.shape[1]; c = (np.arange(-int(90 / px), int(90 / px)) + int(h["look"] / px)) % W; D, K = dep[:, c], kind[:, c]; top = np.minimum(sky[c].astype(int), D.shape[0] - 1); deg = lambda m: round(float(m.sum()) * px)
    over = D[top, np.arange(len(c))]; wet = (K == 1) & (D > 100); has = wet.sum(0) >= 4; first = np.where(has, wet.argmax(0), 1); above = np.maximum(first - 2, 0); i = np.arange(len(c)); shore = D[above, i]; land = has & (shore > D[first, i]) & (K[above, i] != 255)
    near = (top < int((UP - 1.5) / px)) & (over < 120); k3 = lambda a: int(round(float(a)))
    return dict(open_deg=180 - deg(near), water_deg=deg(has), sea_deg=deg(has & (K[above, i] == 255)), shore_deg=deg(land), shore_m=k3(np.median(shore[land])) if land.sum() * px > 3 else None, tree_deg=deg(near & (K[top, i] == 3)))


def main(homes, V, out, keys):
    os.makedirs(out, exist_ok=True)
    for h in json.load(open(homes)):
        if keys and h["key"] not in keys: continue
        t = time.time(); S = setting(h, V); t1 = time.time(); px = PX / SS
        img, dep, sky, kind = draw(h["eye"], S["x"], S["y"], *S["A"], *S["B"], *S["C"], *S["oc"], S["tide"], R1, R5, FAR, UP, DOWN, px, ROOF, WALL)
        H, W = img.shape[0] // SS, img.shape[1] // SS; a = img[:H * SS, :W * SS].reshape(H, SS, W, SS, 3).mean((1, 3)); Image.fromarray((np.clip(a, 0, 1) * 255).astype("uint8")).save(f"{out}/{h['key']}.webp", quality=88, method=5)
        ft = dep[:H * SS:SS, :W * SS:SS]; json.dump(dict(h, **facts(h, dep, kind, sky, px), roof=round(S["roof"], 1), up=UP, down=DOWN, px=PX, sight=in_sight(h, S, dep, px, S["tide"]), horizon=[round(float(UP - q * px), 2) for q in sky[::40 * SS // SS]], far_km=round(float(ft.max()) / 1000, 1)), open(f"{out}/{h['key']}.json", "w"))
        print(h["key"], f"{W}x{H}", os.path.getsize(f"{out}/{h['key']}.webp") // 1000, "KB; roof", round(S["roof"], 1), "m above ground; set", round(t1 - t), "s, drawn", round(time.time() - t1), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
