"""What changed at each house between two laser surveys: extensions, lofts, sheds, demolitions, felled trees, views lost or gained.

One 5 km square at a time. The earlier flight is the Environment Agency's dated 1 m (or finer) tiles, 2008 on; the later one the
National LIDAR Programme, 2018 to 2021, in two versions: first return (sees the most tree) and last return (sees the least).
The earlier tiles sit between the two, so a plain difference would invent change. A thing is gone only when even the first
return finds nothing there, and new only when the last return still shows it. The flights are levelled to each other on flat
open ground. Every metre goes to the nearest single-address home within 30 m, as in micro_survey.py.

    python survey_change.py <folder with the zips> <square, e.g. ST6070> <positions .parquet> <out .parquet>

The folder holds early_<year>.zip, or .npz as keep() stores it (one or more; the latest is used first and older ones fill its gaps), first.zip, last.zip and ground.zip.
"""
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.ndimage as ndi
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from scipy.spatial import cKDTree

from micro_survey import N, REACH, corner, layer

EYE, WAYS = 4.5, 24                                                                    # an upstairs window; directions looked in
STEPS = np.r_[np.arange(3, 60, 2), np.arange(60, 160, 4), np.arange(160, 401, 10)]     # metres out


def dated(zip_path, e0, n0):
    """The 1 m grid of a square and the day each metre was flown (years, e.g. 2014.96); finer tiles are averaged to 1 m."""
    out, day = np.full((N, N), np.nan, "float32"), np.full((N, N), np.nan, "float32")
    with zipfile.ZipFile(zip_path) as z:
        for f in [i for i in z.namelist() if i.lower().endswith((".tif", ".asc"))]:
            d = re.findall(r"(?<!\d)((?:19|20)\d{2})(\d{2})(\d{2})(?!\d)", f); when = int(d[-1][0]) + (int(d[-1][1]) - 1) / 12 + int(d[-1][2]) / 365 if d else np.nan
            with MemoryFile(z.read(f)) as m, m.open() as r:
                a = r.read(1).astype("float32"); a[(a == r.nodata) | (np.abs(a) > 9000)] = np.nan; q = int(round(1 / r.res[0])); x, y = r.bounds.left - e0, n0 + N - r.bounds.top
            if q > 1:
                h, w = a.shape[0] // q * q, a.shape[1] // q * q; a = a[:h, :w].reshape(h // q, q, w // q, q).mean((1, 3))
            x, y = int(round(x)), int(round(y)); h, w = a.shape; ys, xs = slice(max(y, 0), min(y + h, N)), slice(max(x, 0), min(x + w, N))
            if q >= 1 and ys.stop > ys.start and xs.stop > xs.start:
                b = a[ys.start - y:ys.stop - y, xs.start - x:xs.stop - x]; good = np.isfinite(b); out[ys, xs][good] = b[good]; day[ys, xs][good] = when
    return out, day


def keep(path, a, day):
    """A read grid stored small: centimetres and tenths of a month."""
    np.savez_compressed(path, a=np.where(np.isfinite(a), np.round(a * 100), -32768).astype("int32"), d=np.where(np.isfinite(day), np.round((day - 1990) * 120), -1).astype("int16"))


def kept(path):
    z = np.load(path); a, d = z["a"].astype("float32"), z["d"].astype("float32"); return np.where(a == -32768, np.nan, a / 100).astype("float32"), np.where(d < 0, np.nan, 1990 + d / 120).astype("float32")


def broken(h):
    """Broken all round: a crown, not a roof or its edge."""
    m = ndi.uniform_filter(h, 3); return ndi.minimum_filter(np.sqrt(np.maximum(ndi.uniform_filter(h * h, 3) - m * m, 0)), 3) > .45


def level(a, b, flat):
    """How far a sits above b on flat open ground, block by block."""
    q = 250; d = np.where(flat, a - b, np.nan)[:N // q * q, :N // q * q].reshape(N // q, q, N // q, q).transpose(0, 2, 1, 3).reshape(N // q, N // q, -1)
    m = np.nanmedian(d, 2); m[np.isfinite(d).sum(2) < 400] = np.nan; whole = np.nanmedian(m) if np.isfinite(m).any() else 0.; m = np.where(np.isfinite(m), m, whole)
    return np.kron(ndi.median_filter(m, 3), np.ones((q, q))).astype("float32")


def skyline(S, G, own, built, row, col):
    """Degrees the skyline stands above level in each direction from an upstairs window, the house itself left out."""
    eye = G[row, col] + EYE; t = np.arange(WAYS) * 2 * np.pi / WAYS; best = np.zeros((len(row), WAYS), "float32"); me = np.arange(len(row))[:, None]
    for s in STEPS:
        r, c = (row[:, None] - np.round(s * np.cos(t)).astype(int)), (col[:, None] + np.round(s * np.sin(t)).astype(int)); inside = (r >= 0) & (r < N) & (c >= 0) & (c < N); r, c = np.clip(r, 0, N - 1), np.clip(c, 0, N - 1)
        a = (S[r, c] - eye[:, None]) / s; a[~inside | ((own[r, c] == me) & built[r, c]) | ~np.isfinite(a)] = 0; np.maximum(best, a, out=best)
    return np.degrees(np.arctan(best))


def main(folder, name, positions, out, picture=None):
    e0, n0 = corner(name); tr = from_origin(e0, n0 + N, 1, 1); F = Path(folder); E, day0 = np.full((N, N), np.nan, "float32"), np.full((N, N), np.nan, "float32")
    for p in sorted(F.glob("early_*"), reverse=True):
        a, d = kept(p) if p.suffix == ".npz" else dated(p, e0, n0); gap = ~np.isfinite(E) & np.isfinite(a); E[gap], day0[gap] = a[gap], d[gap]
    (T, day1), (L, _), (G, _) = (dated(F / f"{p}.zip", e0, n0) for p in ("first", "last", "ground")); both = np.isfinite(E) & np.isfinite(T) & np.isfinite(L) & np.isfinite(G); G = np.where(np.isfinite(G), G, np.nanmedian(G)).astype("float32")
    built = rasterize([(g, 1) for g in layer(e0, n0, ("Building", "ImportantBuilding"))], (N, N), transform=tr, dtype="uint8").astype(bool); road = rasterize([(g, 1) for g in layer(e0, n0, ("Road",)).buffer(3.5)], (N, N), transform=tr, dtype="uint8").astype(bool)
    flat = both & ~built & (np.abs(T - G) < .15) & (np.abs(L - G) < .15) & (np.abs(E - G) < .8); off = level(E, L, flat); E -= off
    h0, h1, h2 = (np.where(both, x - G, 0).astype("float32") for x in (E, T, L)); near = ndi.binary_dilation(built, iterations=2); b0, b2 = broken(h0), broken(h2); sq = np.ones((3, 3), bool)
    two = np.ones((2, 2), bool); leafy = (np.abs(h1 - h2) > .4).astype("float32")                                       # the two versions agree on a roof and differ in a crown

    def blobs(m, least=6):
        lab, n = ndi.label(ndi.binary_opening(m, two)); size = np.bincount(lab.ravel(), minlength=n + 1).astype(float); ok = (size >= least) & (np.bincount(lab.ravel(), leafy.ravel(), n + 1) / np.maximum(size, 1) < .3); ok[0] = False; return lab, size, ok
    house = ndi.binary_dilation(both & built & (h0 > 2.2), iterations=2); lab, size, ok = blobs(both & (h0 < 1.3) & (h2 > 1.9) & (h2 - h0 > 1.3) & ~road); joined = np.zeros(len(ok), bool); joined[np.unique(lab[house])] = True     # stands now, was not there
    ext, shed, tall = (ok & joined)[lab], (ok & ~joined)[lab] & (h2 < 4.2), (ok & ~joined & (size >= 25))[lab] & (h2 >= 4.2)
    lab, _, ok = blobs(both & built & (h0 > 2.2) & (h2 - h0 > .9)); up = ok[lab]; razed = ndi.binary_opening(both & (h0 > 2) & (h1 < 1), sq) & (built | ~b0) & (h0 < 12)
    fell = ndi.binary_opening(both & (h0 > 4) & (h1 < 1.5) & ~near, np.ones((2, 2), bool)) & ndi.binary_dilation(b0, iterations=1); grew = both & ~near & (h0 < 1.5) & (h2 > 3) & b2
    h = pd.read_parquet(positions); h = h[(h.x >= e0) & (h.x < e0 + N) & (h.y >= n0) & (h.y < n0 + N) & (h.n_uprn == 1)].drop_duplicates(["x", "y"]).reset_index(drop=True); k = len(h); row, col = (n0 + N - 1 - h.y).to_numpy(), (h.x - e0).to_numpy()
    seed = np.zeros((N, N), bool); seed[row, col] = True; who = np.full((N, N), -1, "int32"); who[row, col] = np.arange(k); dist, (iy, ix) = ndi.distance_transform_edt(~seed, return_indices=True); own = who[iy, ix]; del iy, ix, who; mine = dist <= REACH
    D = pd.DataFrame({"uprn": h.uprn}); area = lambda m: np.bincount(own[mine & m], minlength=k)                                                                         # noqa: E731
    for c, m in (("ext_m2", ext), ("shed_new_m2", shed), ("up_m2", up), ("razed_m2", razed), ("felled_m2", fell), ("grew_m2", grew)):
        D[c] = area(m)
    q = mine & fell; t = np.zeros(k); np.maximum.at(t, own[q], h0[q]); D["felled_top"] = t; around = lambda m, r: (ndi.uniform_filter(m.astype("float32"), 2 * r + 1) * (2 * r + 1) ** 2)[row, col]       # noqa: E731
    D["felled_near_m2"] = np.maximum(around(fell, 40) - D.felled_m2, 0); D["built_near_m2"] = np.maximum(around(ext | shed | tall, 75) - D.ext_m2 - D.shed_new_m2, 0); D["tall_near_m2"] = around(tall, 75); D["razed_near_m2"] = np.maximum(around(razed, 75) - D.razed_m2, 0)
    hide = lambda s: np.where(both, s, np.nan); s0, s1, s2 = (skyline(hide(x), G, own, built, row, col) for x in (E, T, L)); lost, won = np.maximum(s2 - s0 - 1, 0), np.maximum(s0 - s1 - 1, 0)              # noqa: E731
    D["sky"] = s0.mean(1); D["view_lost"], D["view_won"] = lost.mean(1), won.mean(1); D["view_lost_most"], D["view_won_most"] = lost.max(1), won.max(1); D["open_lost"] = ((s0 < 5) & (s2 > 9)).sum(1); D["open_won"] = ((s0 > 9) & (s1 < 5)).sum(1)
    _, nb = cKDTree(np.c_[h.x, h.y]).query(np.c_[h.x, h.y], 9); nb = nb[:, 1:]; D["ext_street"] = (D.ext_m2.to_numpy()[nb] >= 8).mean(1); D["up_street"] = (D.up_m2.to_numpy()[nb] >= 6).mean(1)
    D["surveyed"] = np.bincount(own[mine], both[mine], k) / np.maximum(np.bincount(own[mine], minlength=k), 1); D["roof_m2"] = area(built & both & (h2 > 2)); D["day0"], D["day1"] = day0[row, col], day1[row, col]; D["square"] = name; D.to_parquet(out)
    U = D[D.surveyed > .9]; print(name, k, "homes;", len(U), "surveyed twice;", f"flown {U.day0.quantile(.1):.1f} to {U.day0.quantile(.9):.1f} and {U.day1.median():.1f}; level {np.median(off):+.2f} m;", {c: round(float((U[c] >= v).mean()), 3) for c, v in dict(ext_m2=8, up_m2=6, shed_new_m2=8, razed_m2=8, felled_m2=8, felled_near_m2=30, open_lost=1, open_won=1, view_lost=.5, view_won=.5).items()}, flush=True)
    if picture:
        from PIL import Image
        c = ndi.uniform_filter(both.astype("float32"), 400); r0, c0 = np.unravel_index(c.argmax(), c.shape); r0, c0 = int(np.clip(r0 - 200, 0, N - 400)), int(np.clip(c0 - 200, 0, N - 400)); w = (slice(r0, r0 + 400), slice(c0, c0 + 400))
        sh = lambda s: np.clip(.6 + .35 * np.add(*np.gradient(np.nan_to_num(s))) / np.sqrt(1 + sum(g ** 2 for g in np.gradient(np.nan_to_num(s)))), 0, 1)[..., None] * 255                                 # noqa: E731
        im = np.repeat(sh(L[w]), 3, 2)
        for m, colour in ((ext, (230, 40, 30)), (up, (250, 160, 20)), (shed, (190, 60, 200)), (tall, (120, 0, 0)), (razed, (30, 80, 230)), (fell, (20, 170, 60))):
            im[m[w]] = colour
        o = np.concatenate([np.repeat(sh(E[w]), 3, 2), np.full((400, 6, 3), 255.), np.repeat(sh(T[w]), 3, 2), np.full((400, 6, 3), 255.), im], 1).astype("uint8"); Image.fromarray(o).resize((o.shape[1] * 3 // 2, 600), 0).save(picture)


if __name__ == "__main__":
    main(*sys.argv[1:6])
