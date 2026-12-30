"""A resin-printable relief of the ground and water one house looks out over.

One height map, so it is a closed solid by construction. All land is shown alike, seen from the windows or not: the
bare ground as surveyed, with the buildings and trees that stood on it when the survey was flown. The sea is level, with
the boats that lay on it that day; or, given a grid of depths, it is taken away and the seabed shown instead, without the boats: the laser saw only their tops, so they would stand on the seabed as pillars. Nothing is drawn larger than it is on the map, the
house included. The shape of the ground and the seabed is stretched upwards (GROUND) so that hills and channels can be felt at
this size; what stands on it is stretched less (UP), so that trees and houses do not turn into spikes.

Usage: python viewshed_relief.py <work dir> <out.stl> [triangles] [seabed .npy or -] [step, mm]
The seabed file is metres above the survey datum (so negative), 1 m grid, no gaps.
Work dir holds fz.npy (first return), dtm.npy (bare ground) and masks.npz from relief_ground.py.
"""
import struct
import sys

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy import ndimage as ndi

from relief_frame import E0, N1, NX, NY, WIN

WIDE = 228.0                                          # model width, mm; it is printed standing, so this is its height on the plate
PITCH = 0.05                                          # height-map step, mm: 1.6 m on the ground, against a 1 m survey
MM = WIDE / (WIN[1] - WIN[0])                         # millimetres per metre on the ground: 1 to 32,900
GROUND = 4.0                                          # heights of the land and depths of the sea, against true
UP = 2.5                                              # and of what stands on it or floats: trees, buildings, boats
SHORE = 0.3                                           # mm: with a level sea, the lowest land stands this far above it so that the coast can be seen
BASE, LEAST = 5.0, 2.2                                # mm below the sea; and, with a seabed, below its deepest point
STRIP, FRONT = 7.5, 2.0                               # name strip: depth, and thickness left at the front edge
TALLEST = 70.0                                        # metres: above the tallest crane; anything higher is a bird or a stray return
BOATS = ((181_604, 32_667),)                          # a ship alongside on the day of the survey: it floats, so it is not a pier
NAME = "FORT HOUSE  ·  ST MAWES"


def to_model(a, how=Resampling.average):
    """1 m grid -> model grid, averaging."""
    m = PITCH / MM; nx = int(round(WIDE / PITCH)) + 1; ny = int(round((WIN[3] - WIN[2]) * MM / PITCH)) + 1
    out = np.zeros((ny, nx), "float32")
    reproject(a.astype("float32"), out, src_transform=from_origin(E0, N1, 1, 1), src_crs="EPSG:27700",
              dst_transform=from_origin(WIN[0] - m / 2, WIN[3] + m / 2, m, m), dst_crs="EPSG:27700", resampling=how, num_threads=2)
    return out


def disc(mm):
    r = max(int(round(mm / PITCH)), 1); yy, xx = np.mgrid[-r:r + 1, -r:r + 1]; return yy * yy + xx * xx <= r * r + .5


def tidy(mask, close, least):
    """Fill gaps up to twice close (mm) across and drop specks under least (square mm)."""
    r = max(int(round(close / PITCH)), 1); least = least / PITCH ** 2; yy, xx = np.mgrid[-r:r + 1, -r:r + 1]; disk = yy * yy + xx * xx <= r * r + .5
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
    f = ImageFont.truetype(FONT, int(4 / PITCH * k)); gap = .9 / PITCH * k
    w = sum(d.textlength(c, font=f) for c in NAME) + gap * (len(NAME) - 1); x = (nx * k - w) / 2
    for c in NAME:
        d.text((x, ny * k / 2), c, font=f, fill=255, anchor="lm"); x += d.textlength(c, font=f) + gap
    return np.asarray(im.resize((nx, ny), Image.LANCZOS), "float32") / 255


FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"


def survey(D, floor):
    """Bare ground, what stands on it, the sea, and what floats on it. Piers and breakwaters count as land."""
    f = np.load(D + "/fz.npy").astype("float32") / 100; g = np.load(D + "/dtm.npy").astype("float32") / 100
    g0 = g; m = np.load(D + "/masks.npz"); sea = np.unpackbits(m["sea"])[:f.size].reshape(f.shape).astype(bool)
    up = sea & (f > 2.5); lab, n = ndi.label(up); keep = np.zeros(n + 1, bool); keep[np.unique(lab[up & ndi.binary_dilation(~sea, iterations=2)])] = True; keep[0] = False
    for e, nn in BOATS: keep[np.unique(lab[N1 - nn - 60:N1 - nn + 60, e - E0 - 90:e - E0 + 90][:, :175])] = False
    pier = keep[lab]; sea &= ~pier; g = np.where(sea | (g < -300), 0, np.maximum(g, floor)); g[pier] = 0
    top = np.where(sea | (f < -300), 0, np.clip(f - g, 0, TALLEST)); top[top < .4] = 0                                              # grass and survey noise are not buildings
    roof = np.unpackbits(m["bld"])[:f.size].reshape(f.shape).astype(bool) & (top > 1.5); flat = ndi.median_filter(top, 3); top = np.where(roof & (np.abs(top - flat) < 1.5), flat, top)      # noise off the roofs; corners, towers and tall chimneys left as they are
    # what floats: the flights met different tides, so each boat is measured from the water within 60 m of it, and must stand clear of any beach
    q = np.where(sea & (f > -300), f, np.nan)[:NY // 4 * 4, :NX // 4 * 4].reshape(NY // 4, 4, NX // 4, 4); low = np.nanmin(np.where(np.isnan(q), 99, q), (1, 3)); still = ndi.grey_dilation(ndi.grey_erosion(low, 15), 15)
    raised = np.nanmedian(q, (1, 3)) - still; flat = (np.nanstd(q, (1, 3)) < .12) & (raised > .4) & (raised < 5); lf, k = ndi.label(flat); flat = (np.bincount(lf.ravel()) >= 12)[lf] & flat      # a strip of water flown at a higher tide: level, and 200 square metres or more
    seam = ndi.binary_dilation(flat, iterations=3) | (ndi.maximum_filter(still, 13) - ndi.minimum_filter(still, 13) > .2); seam = np.repeat(np.repeat(seam, 4, 0), 4, 1)
    high = ndi.maximum_filter(still, 61); high = np.where(high - still > .3, high, 999); high = np.repeat(np.repeat(high, 4, 0), 4, 1); scrap = np.abs(f - high) < .3      # patches of the higher tide, where two flights meet
    still = np.repeat(np.repeat(still, 4, 0), 4, 1); afloat = np.where(sea & (f > -300), f - np.maximum(still, np.where(g0 < -300, -99, g0)), 0)
    lab, n = ndi.label(ndi.binary_opening(afloat > .9, np.ones((2, 2)))); i = np.arange(n + 1); area = np.bincount(lab.ravel(), minlength=n + 1); fill = area / np.maximum(ndi.maximum(ndi.distance_transform_edt(lab > 0), lab, i) ** 2, 1)
    boat = (area >= 8) & (fill < 60) & ((ndi.mean(seam, lab, i) < .1) | (ndi.maximum(afloat, lab, i) > 8)); boat &= ((ndi.mean(scrap, lab, i) < .5) | (ndi.standard_deviation(f, lab, i) > .25)); boat[0] = False; afloat = np.where(boat[lab], np.clip(afloat, 0, TALLEST), 0); print("boats and pontoons on the water:", int(boat.sum()))
    clear = np.where(f - ndi.maximum_filter(np.where(g0 < -300, 0, g0), 7) > 2, top, 0); return g, top, sea, afloat, clear               # what rises above all the ground within 3 m


def upright(A, peak):
    """Everything as tall as it was surveyed. A lighthouse, a mast or a lone tree can be too slender to print, so where one stands clear
    of what is round it, it is made wider and never shorter: at least 0.15 mm across, and 0.25 mm if it rises over 0.8 mm. A is the
    average height in each cell; peak is the tallest there, and 0 where nothing rises above the ground beside it (the lip of a cliff or a
    dock is not an object). Woods keep their average height, and hedges and walls, which hold themselves up, their width."""
    Z = UP * MM; body = ndi.grey_opening(A, footprint=disc(.10)); lines = body
    for k in (np.ones((1, 7)), np.ones((7, 1)), np.eye(7), np.eye(7)[::-1]): lines = np.maximum(lines, ndi.grey_opening(A, footprint=k.astype(bool)))
    lone = ndi.uniform_filter(A, 7) < .5 * peak
    tip = lone & (peak >= ndi.maximum_filter(peak, 3)) & (peak - lines > .2 / Z); spread = lambda m: ndi.grey_dilation(np.where(m, A, 0), footprint=disc(.05))
    A = np.where(tip, np.maximum(A, peak), A); A = np.maximum(A, spread(tip))                            # averaging had taken the tops off
    near = ndi.maximum_filter(np.where(lone, peak, 0), 3); tall = (near > 0) & (A - body > .8 / Z) & (A > .5 * near); print("lone thin features at full height:", int(tip.sum()), flush=True)
    return np.maximum(A, spread(tall))


def heights(D, bed=None):
    g, top, sea, afloat, clear = survey(D, 0 if bed is None else -9); land1 = to_model(~sea); wl = np.maximum(land1, .05)
    coast = ndi.gaussian_filter(land1, .08 / PITCH); land = tidy(coast > .5, .05, .4)                                            # the shoreline rounded to what a printer can show
    G = to_model(g) / wl; A = to_model(top) / wl; near = ndi.distance_transform_edt(land1 < .3, return_distances=False, return_indices=True); G, A = G[near[0], near[1]], A[near[0], near[1]]
    A = upright(A, to_model(clear, Resampling.max)[near[0], near[1]])
    shore = SHORE if bed is None else 0; ground = shore + GROUND * MM * G + UP * MM * A
    if bed is None:
        F = upright(to_model(afloat), to_model(afloat, Resampling.max)); water = UP * MM * F
    else:
        ws = to_model(sea); B = np.minimum(to_model(np.where(sea, np.minimum(np.load(bed), 0), 0)) / np.maximum(ws, .05), 0)
        off = ndi.distance_transform_edt(ws < .5, return_distances=False, return_indices=True); water = GROUND * MM * np.where(ws < .5, B[off[0], off[1]], B)
    w = np.clip((ndi.gaussian_filter(np.where(land == (coast > .5), coast, land), .06 / PITCH) - .5) * 1.8 + .5, 0, 1); w = w * w * (3 - 2 * w); h = (water * (1 - w) + ground * w).astype("float32")
    info = dict(top=float(h.max()), deepest=float(h.min()), land=float(land.mean()), built_or_wooded=float((A[land] > 1.5).mean()))
    # the name strip in front of the southern edge
    base = BASE if bed is None else float(np.ceil((LEAST - h.min()) * 2) / 2)
    nx = h.shape[1]; ns = int(round(STRIP / PITCH)); y = (np.arange(1, ns + 1) / ns)[:, None]; front = -.3 if bed is None else float(h[-1].min()) - .1       # with a seabed the strip starts below it, leaving a cut face
    slope = front - max(base - FRONT + front, 0) * np.clip((y - .1) / .9, 0, 1) * np.ones((1, nx))
    letters = np.zeros_like(slope); t = int(.13 * ns); letters[t:] = lettering(nx, ns - t)
    slope = slope - .5 * np.clip(letters * 1.4 - .2, 0, 1)
    return np.vstack([h, slope.astype("float32")]), land, base, info


def tiles(h, tol):
    """The height map as triangles, large where it is smooth and one step wide where it is not, never out by much more than tol (mm) at any
    point of the grid. Right triangles halved again and again (Evans, Kirkpatrick and Townsend, 2001), so there are no cracks; the
    border keeps every point. It saves the thinning step from having to hold the whole grid in memory."""
    ny, nx = h.shape; k = int(np.ceil(np.log2(max(ny, nx) - 1))); N = 2 ** k; z = np.zeros((N + 1, N + 1), "float32"); z[:ny, :nx] = h
    E = np.zeros_like(z); E[:ny, 0] = E[:ny, nx - 1] = E[0, :nx] = E[ny - 1, :nx] = np.inf                  # how far out the surface would be without this point, or without any point that needs it
    for s in 2 ** np.arange(k):
        t = 2 * s; V, H, C = E[s::t, ::t], E[::t, s::t], E[s::t, s::t]
        np.maximum(V, np.abs(z[s::t, ::t] - (z[:-1:t, ::t] + z[t::t, ::t]) / 2), out=V); np.maximum(H, np.abs(z[::t, s::t] - (z[::t, :-1:t] + z[::t, t::t]) / 2), out=H)
        for q in (V[:, :-1], V[:, 1:], H[:-1], H[1:]): np.maximum(C, q, out=C)
        P = z[::t, ::t]; Q = E[::t, ::t]
        for i in (0, 1):
            for j in (0, 1):
                c = C[i::2, j::2]
                if not c.size: continue
                m, n = c.shape; at = lambda A, y, x: A[i + y::2, j + x::2][:m, :n]
                w, o = (((0, 0), (1, 1)), ((0, 1), (1, 0))) if i == j else (((0, 1), (1, 0)), ((0, 0), (1, 1)))
                np.maximum(c, np.abs(z[s::t, s::t][i::2, j::2] - (at(P, *w[0]) + at(P, *w[1])) / 2), out=c)
                if t < N:
                    for y, x in o: r = at(Q, y, x); np.maximum(r, c, out=r)
    W = N + 1; T = np.array([[N * W + N, 0, N * W], [0, N * W + N, N]], "int64"); done = []; E = E.ravel()
    for _ in range(2 * k):
        T = T[(T.min(1) // W < ny - 1) & ((T % W).min(1) < nx - 1)]; m = (T[:, 0] + T[:, 1]) // 2; cut = E[m] > tol; done.append(T[~cut]); T = T[cut]; m = m[cut]
        T = np.concatenate([np.column_stack([T[:, 2], T[:, 0], m]), np.column_stack([T[:, 1], T[:, 2], m])])
    done.append(T); T = np.concatenate(done); T = T[(T.max(1) // W < ny) & ((T % W).max(1) < nx)]
    return (T // W) * nx + T % W


def solid(h, base, tol=0.004):
    """The height map as a closed solid: top, four walls, flat underside."""
    ny, nx = h.shape; f = tiles(h, tol); use = np.zeros(ny * nx, bool); use[f.ravel()] = True; new = np.cumsum(use) - 1; g = np.flatnonzero(use); f = new[f]
    top = np.column_stack([g % nx * PITCH, (ny - 1 - g // nx) * PITCH, h.ravel()[g] + base]).astype("float32"); print("triangles before thinning", len(f), flush=True)
    ring = new[np.concatenate([np.arange(nx) + (ny - 1) * nx, np.arange(ny - 2, -1, -1) * nx + nx - 1, np.arange(nx - 2, -1, -1), np.arange(1, ny - 1) * nx])]   # anticlockwise from the front left
    n = len(top); low = top[ring].copy(); low[:, 2] = 0; k = len(ring); j = np.arange(k); q = (j + 1) % k
    mid = np.array([[top[:, 0].mean(), top[:, 1].mean(), 0]], "float32")
    walls = np.concatenate([np.column_stack([ring[j], n + j, n + q]), np.column_stack([ring[j], n + q, ring[q]])])
    under = np.column_stack([np.full(k, n + k), n + q, n + j])
    return np.vstack([top, low, mid]), np.concatenate([f, walls, under]).astype("int32")


def close_up(v, f, sea=None):
    """Corners that meet made one, and empty and folded triangles dropped. The sea is made dead level again, so no print layer shows on it as a contour."""
    v = np.array(v, "float32")
    if sea is not None: v[np.abs(v[:, 2] - sea) < .012, 2] = sea
    v, inv = np.unique(np.round(v, 4), axis=0, return_inverse=True); f = inv.ravel()[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); f = f[np.linalg.norm(n, axis=1) > 0]
    _, i, c = np.unique(np.sort(f, 1), axis=0, return_inverse=True, return_counts=True); return v, f[c[i.ravel()] == 1]                # two triangles back to back are a fold with no thickness: both go, and the surface closes behind them


def write_stl(path, v, f):
    t = v[f]; nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-20)
    rec = np.zeros(len(f), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]); rec["n"] = nrm; rec["v"] = t
    with open(path, "wb") as fh:
        fh.write(b"Fort House, St Mawes: the view from the windows. Millimetres.".ljust(80)); fh.write(struct.pack("<I", len(f))); fh.write(rec.tobytes())


if __name__ == "__main__":
    D, out = sys.argv[1:3]; want = int(sys.argv[3]) if len(sys.argv) > 3 else 2_600_000
    bed = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None; PITCH = float(sys.argv[5]) if len(sys.argv) > 5 else PITCH
    h, land, base, info = heights(D, bed); np.savez_compressed(out.replace(".stl", "_relief.npz"), h=h, land=land, base=base, pitch=PITCH)
    print({k: round(v, 3) for k, v in info.items()}); print("size mm", round((h.shape[1] - 1) * PITCH, 2), round((h.shape[0] - 1) * PITCH, 2), round(float(h.max() + base), 2), "scale 1 to", round(1000 / MM), "base", base)
    print("solid volume ml", round(float((h + base).mean() * (h.shape[1] - 1) * PITCH * (h.shape[0] - 1) * PITCH / 1000), 1), flush=True)
    if want == 0: sys.exit()
    v, f = solid(h, base); del land
    import fast_simplification as fs
    for agg in (3, 6):                                                                 # gently first; harder only if that leaves too many
        if len(f) > want: v, f = close_up(*fs.simplify(v, f, target_count=want, agg=agg), None if bed else base)
    write_stl(out, v, f); np.savez_compressed(out.replace(".stl", ".npz"), v=v, f=f); print("triangles", len(f), "corners", len(v))
