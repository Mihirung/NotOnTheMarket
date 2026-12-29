"""A resin-printable relief of everything one house can see.

The model is one height map, so it is a closed solid by construction. Land the
windows can see keeps its real shape, with its trees and buildings, and stands
proud; land they cannot see is bare ground, plain and set a little lower. The sea
is flat, with the water in sight a fraction higher than the water that is hidden,
so the reach of the view shows as a fan. Given a grid of depths, the sea is taken
away and the seabed is shown instead, as it is: the fan is left off it, because its
straight edges read as stray lines across the channels. The house is drawn larger
than life so it can be found.

Usage: python viewshed_relief.py <work dir> <out.stl> [target triangles] [seabed .npy]
The seabed file is metres above the survey datum (so negative), 1 m grid, no gaps.
Work dir holds z.npy, dtm.npy (cm, int16, 1 m), masks.npz, seen_n.npy, house.py.
"""
import struct
import sys

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy import ndimage as ndi

E0, N1 = 180_000, 35_000                              # the survey grids' corner
WIN = (180_300, 186_900, 30_750, 34_100)              # what the model covers: west, east, south, north
WIDE, PITCH = 208.0, 0.1                              # model width and height-map step, mm
MM = WIDE / (WIN[1] - WIN[0])                         # millimetres per metre on the ground: 1 to 31,730
UP, UP_TOP = 3.0, 2.0                                 # heights: land three times true, trees and buildings twice
SHORE, STEP, HIDDEN_SEA = 0.95, 0.35, 0.30            # mm: land above sea, seen above unseen, seen sea above unseen
BASE = 5.0                                            # mm below the sea
STRIP, FRONT = 7.5, 2.0                               # name strip: depth, and thickness left at the front edge
HOUSE, CASTLE = 7.0, 2.2                              # drawn this many times life size, so they can be found
UP_BED, BED_BASE = 5.0, 8.0                           # with a seabed: depths five times true, thicker base
NAME = "FORT HOUSE  ·  ST MAWES"


def to_model(a, how=Resampling.average):
    """1 m grid -> model grid, averaging."""
    m = PITCH / MM; nx = int(round(WIDE / PITCH)) + 1; ny = int(round((WIN[3] - WIN[2]) * MM / PITCH)) + 1
    out = np.zeros((ny, nx), "float32")
    reproject(a.astype("float32"), out, src_transform=from_origin(E0, N1, 1, 1), src_crs="EPSG:27700",
              dst_transform=from_origin(WIN[0] - m / 2, WIN[3] + m / 2, m, m), dst_crs="EPSG:27700", resampling=how, num_threads=2)
    return out


def tidy(mask, close, least):
    """Fill gaps and drop specks too small to print."""
    r = int(close); yy, xx = np.mgrid[-r:r + 1, -r:r + 1]; disk = yy * yy + xx * xx <= r * r + .5
    m = ndi.binary_closing(np.pad(mask, r), disk)[r:-r, r:-r]
    for flip in (False, True):
        q = ~m if flip else m
        lab, k = ndi.label(q); size = np.bincount(lab.ravel()); small = size < least; small[0] = False
        m = m | small[lab] if flip else m & ~small[lab]
    return m


def lettering(nx, ny):
    """The name as a mask, cap height set by the strip."""
    from PIL import Image, ImageDraw, ImageFont
    k = 4; im = Image.new("L", (nx * k, ny * k), 0); d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, int(40 * k)); gap = 9 * k
    w = sum(d.textlength(c, font=f) for c in NAME) + gap * (len(NAME) - 1); x = (nx * k - w) / 2
    for c in NAME:
        d.text((x, ny * k / 2), c, font=f, fill=255, anchor="lm"); x += d.textlength(c, font=f) + gap
    return np.asarray(im.resize((nx, ny), Image.LANCZOS), "float32") / 255


FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"


def heights(D, bed=None):
    sys.path.insert(0, D); import house as Hh
    z = np.load(D + "/z.npy").astype("float32") / 100; g = np.load(D + "/dtm.npy").astype("float32") / 100
    m = np.load(D + "/masks.npz"); sea = np.unpackbits(m["sea"])[:z.size].reshape(z.shape).astype(bool)
    seen = np.load(D + "/seen_n.npy") > 0
    g = np.where(sea, 0, np.maximum(g, 0)); above = np.where(sea, 0, np.clip(z - g, 0, 40))
    coast = ndi.gaussian_filter(to_model(~sea), 1.8); land = tidy(coast > .5, 1, 250)      # the shoreline rounded to what a printer can show
    G = to_model(g); A = to_model(above)
    # what is seen, as a share of each model cell of its own kind
    wl = to_model(~sea); ws = to_model(sea)
    sl = to_model(seen & ~sea) / np.maximum(wl, .05); ss = to_model(seen & sea) / np.maximum(ws, .05)
    S_land = tidy((ndi.gaussian_filter(sl, 1) > .45) & land, 3, 90) & land
    S_sea = tidy((ndi.gaussian_filter(ss, 1.2) > .5) & ~land, 7, 900) & ~land
    A = ndi.gaussian_filter(A, .55)
    A = np.minimum(A, ndi.grey_opening(A, footprint=np.ones((5, 5))) + 3.0)               # nothing thinner than 0.5 mm stands more than 0.2 mm proud
    A = np.minimum(A, 14)
    smooth = ndi.gaussian_filter(np.where(land, G, 0), 2) / np.maximum(ndi.gaussian_filter(land.astype("float32"), 2), .15)
    soft = lambda m, r=1.1: np.clip((ndi.gaussian_filter(m.astype("float32"), r) - .5) * 1.9 + .5, 0, 1)      # clean edges, two or three steps wide
    near = ndi.distance_transform_edt(~land, return_distances=False, return_indices=True); fill = lambda a: a[near[0], near[1]]
    unseen = SHORE - STEP + UP * MM * smooth
    real = SHORE + UP * MM * G + UP_TOP * MM * A
    ws_ = soft(S_land | ~land, 2.6); ground = fill(unseen) * (1 - ws_) + np.where(land, real, fill(np.where(S_land, real, SHORE))) * ws_
    wsea = soft(S_sea | land, 8); wsea = wsea * wsea * (3 - 2 * wsea)                       # an S-shaped slope about 1 mm wide: a sharp step here read as lines ruled across the water
    if bed is None:
        water = -HIDDEN_SEA * (1 - wsea)
    else:
        B = np.minimum(to_model(np.where(sea, np.minimum(np.load(bed), 0), 0)) / np.maximum(ws, .05), 0)
        off = ndi.distance_transform_edt(ws < .5, return_distances=False, return_indices=True); B = np.where(ws < .5, B[off[0], off[1]], B)
        water = UP_BED * MM * ndi.gaussian_filter(B, .6)
    wl_ = np.clip((ndi.gaussian_filter(np.where(land == (coast > .5), coast, land), 1.2) - .5) * 1.7 + .5, 0, 1); wl_ = wl_ * wl_ * (3 - 2 * wl_); h = (water * (1 - wl_) + ground * wl_).astype("float32")
    # the house, HOUSE times life size, on level ground: a plain gabled bungalow with its entrance wing
    ny, nx = h.shape; X = WIN[0] + np.arange(nx) * PITCH / MM; Y = WIN[3] - np.arange(ny) * PITCH / MM
    dx, dy = np.meshgrid(X - Hh.C[0], Y - Hh.C[1]); al = (dx * Hh.FWD[0] + dy * Hh.FWD[1]) / HOUSE; ac = -(dx * Hh.LEFT[0] + dy * Hh.LEFT[1]) / HOUSE
    r0 = SHORE + UP * MM * Hh.FLOOR - .45                                    # cut into the bank a little, as the real one is
    # the castle, from the survey itself, enlarged about its own centre so that its three bastions can be made out
    cx, cy = 184_107.0, 32_754.0; u = (X - cx) / CASTLE; v = (Y - cy) / CASTLE; rr = np.hypot(*np.meshgrid(u, v))
    pu, pv = np.meshgrid(cx + u - E0 - .5, N1 - (cy + v) - .5); up_ = ndi.map_coordinates(ndi.gaussian_filter(above[2150:2350, 4000:4220], .8), [pv - 2150, pu - 4000], order=1, mode="constant")
    gc = np.median(g[int(N1 - cy) - 12:int(N1 - cy) + 12, int(cx - E0) - 12:int(cx - E0) + 12]); cast = (rr < 20) & (up_ > 1.2)
    cast = tidy(cast, 1, 30); h = np.where(cast, np.maximum(h, SHORE + UP * MM * gc + UP_TOP * MM * CASTLE * .62 * up_), h)
    # St Anthony's lighthouse, as a small round tower
    lx, ly = np.meshgrid(X - 184_604, Y - 31_149); h = np.where(np.hypot(lx, ly) * MM < .42, SHORE + 1.7, h)
    ring = np.hypot(al / (Hh.L / 2 + 1.6), ac / (Hh.W / 2 + 1.6)); t = np.clip((1.5 - ring) / .45, 0, 1); t = t * t * (3 - 2 * t)      # the slope eased up to a level garden
    h = np.where(cast, h, h * (1 - t) + (r0 + 0.12) * t)
    edge = np.minimum(Hh.L / 2 - np.abs(al), Hh.W / 2 - np.abs(ac)); notch = np.maximum(Hh.W * .08 - ac, al + Hh.L * .31)
    inb = np.clip(np.minimum(edge, notch) * HOUSE * MM / (3 * PITCH) + .5, 0, 1)                        # walls three steps thick, so they come out straight and not ribbed
    k = HOUSE * MM
    main = 1 - np.abs(ac + Hh.W * .21) / (Hh.W * .29); side = 1 - np.abs(al + Hh.L * .10) / (Hh.L * .21)
    roof = np.maximum(np.clip(main, 0, 1), np.where(ac > -Hh.W * .21, np.clip(side, 0, 1), 0))
    h = h * (1 - inb) + (r0 + 0.12 + 1.05 + .85 * roof) * inb
    h = np.minimum(h, ndi.grey_opening(h, footprint=np.ones((5, 5))) + .28)                                 # no tip under 0.5 mm wide stands more than 0.28 mm proud
    info = dict(seen_land_model=float(S_land.sum() * (PITCH / MM) ** 2 / 1e6), seen_sea_model=float(S_sea.sum() * (PITCH / MM) ** 2 / 1e6),
                seen_land_true=float((sl * wl).sum() * (PITCH / MM) ** 2 / 1e6), seen_sea_true=float((ss * ws).sum() * (PITCH / MM) ** 2 / 1e6),
                agree_land=float(((sl > .5) == S_land)[land].mean()), agree_sea=float(((ss > .5) == S_sea)[~land].mean()), top=float(h.max()))
    # the name strip in front of the southern edge
    ns = int(round(STRIP / PITCH)); y = (np.arange(1, ns + 1) / ns)[:, None]
    top = -HIDDEN_SEA if bed is None else min(float(h[-1].min()) - .1, -HIDDEN_SEA)                     # with a seabed the strip starts below it, leaving a cut face
    slope = top - ((BASE if bed is None else BED_BASE) - FRONT + top) * np.clip((y - .1) / .9, 0, 1) * np.ones((1, nx))
    letters = np.zeros_like(slope); t = int(.13 * ns); letters[t:] = lettering(nx, ns - t)
    slope = slope - .5 * np.clip(letters * 1.4 - .2, 0, 1)
    return np.vstack([h, slope.astype("float32")]), S_land, S_sea, land, info


def solid(h, base):
    """The height map as a closed solid: top, four walls, flat underside."""
    ny, nx = h.shape; yy, xx = np.mgrid[0:ny, 0:nx]
    top = np.column_stack([xx.ravel() * PITCH, (ny - 1 - yy.ravel()) * PITCH, h.ravel() + base]).astype("float32")
    i = (yy[:-1, :-1] * nx + xx[:-1, :-1]).ravel(); a, b, c, d = i, i + 1, i + nx, i + nx + 1
    alt = (np.abs(h[:-1, 1:] - h[1:, :-1]) < np.abs(h[:-1, :-1] - h[1:, 1:])).ravel()                        # each square split along the slope's level line, so steep faces come out smooth and not ribbed
    f = np.concatenate([np.column_stack([a, c, d])[~alt], np.column_stack([a, d, b])[~alt], np.column_stack([a, c, b])[alt], np.column_stack([b, c, d])[alt]])
    ring = np.concatenate([np.arange(nx) + (ny - 1) * nx, np.arange(ny - 2, -1, -1) * nx + nx - 1, np.arange(nx - 2, -1, -1), np.arange(1, ny - 1) * nx])   # anticlockwise from the front left
    n = len(top); low = top[ring].copy(); low[:, 2] = 0; k = len(ring); j = np.arange(k); q = (j + 1) % k
    mid = np.array([[top[:, 0].mean(), top[:, 1].mean(), 0]], "float32")
    walls = np.concatenate([np.column_stack([ring[j], n + j, n + q]), np.column_stack([ring[j], n + q, ring[q]])])
    under = np.column_stack([np.full(k, n + k), n + q, n + j])
    return np.vstack([top, low, mid]), np.concatenate([f, walls, under]).astype("int32")


def write_stl(path, v, f):
    t = v[f]; nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-20)
    rec = np.zeros(len(f), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]); rec["n"] = nrm; rec["v"] = t
    with open(path, "wb") as fh:
        fh.write(b"Fort House, St Mawes: the view from the windows. Millimetres.".ljust(80)); fh.write(struct.pack("<I", len(f))); fh.write(rec.tobytes())


if __name__ == "__main__":
    D, out = sys.argv[1:3]
    bed = sys.argv[4] if len(sys.argv) > 4 else None; base = BED_BASE if bed else BASE
    h, sl, ss, land, info = heights(D, bed); np.savez_compressed(out.replace(".stl", "_relief.npz"), h=h, sl=sl, ss=ss, land=land, base=base)
    print({k: round(v, 3) for k, v in info.items()}); print("size mm", (h.shape[1] - 1) * PITCH, (h.shape[0] - 1) * PITCH, h.max() + base, "scale 1 to", round(1000 / MM))
    v, f = solid(h, base)
    import fast_simplification as fs
    want = int(sys.argv[3]) if len(sys.argv) > 3 else 1_200_000
    v, f = fs.simplify(v, f, target_count=want, agg=3)
    v = np.array(v, "float32")
    for lev in () if bed else (base, base - HIDDEN_SEA):                                                  # the sea dead level again, so no print layer shows as a contour on it
        k = np.abs(v[:, 2] - lev) < .012; v[k, 2] = lev
    v = np.asarray(v, "float32"); v, inv = np.unique(np.round(v, 4), axis=0, return_inverse=True); f = inv.ravel()[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); f = f[np.linalg.norm(n, axis=1) > 0]
    write_stl(out, v, f); np.savez_compressed(out.replace(".stl", ".npz"), v=v, f=f); print("triangles", len(f), "corners", len(v))
    print("solid volume ml", round(float((h + base).mean() * (h.shape[1] - 1) * PITCH * (h.shape[0] - 1) * PITCH / 1000), 1))
