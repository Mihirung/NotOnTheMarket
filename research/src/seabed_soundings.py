"""The Hydrographic Office's seabed surveys (seabed.admiralty.co.uk, "User Survey Selection.zip") onto the 1 m grid seabed_grid.py uses.

Each survey comes as a list of soundings: latitude, longitude, height above lowest tide. A cell takes the mean of the
soundings in it; cells up to two metres from one, left empty because the survey's grid lies at an angle to ours or is
coarser, take the average of those around them. Nothing is carried further than that. Old single-beam surveys (a few
thousand points) are written as they are, for checking the others.

Usage: python seabed_soundings.py <the zip> <out folder> [<number> ...]      (one .npz a survey, in whole centimetres, named by its Hydrographic Office number)
"""
import re
import sys
import zipfile

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy import ndimage as ndi

from relief_frame import E0, N1, NX, NY


if __name__ == "__main__":
    src, out = sys.argv[1:3]; to = Transformer.from_crs(4326, 27700, always_xy=True); box = Transformer.from_crs(27700, 4326, always_xy=True)
    lo, la = box.transform([E0, E0, E0 + NX, E0 + NX], [N1, N1 - NY, N1, N1 - NY])
    with zipfile.ZipFile(src) as Z:
        for i in Z.infolist():
            if not i.filename.endswith(".csv.zip"): continue
            title = i.filename.split("/")[0]
            name = re.sub(r"\W", "", (re.search(r"HI ?\d+|\d{4}-\d{6}", title) or [title])[0])
            if len(sys.argv) > 3 and name not in sys.argv[3:]: continue
            S = np.zeros(NX * NY, "float32"); C = np.zeros(NX * NY, "float32"); n = 0
            with Z.open(i) as f, zipfile.ZipFile(f) as z, z.open(z.infolist()[0]) as g:
                for d in pd.read_csv(g, header=0, names=["la", "lo", "z"], dtype="float64", chunksize=2_000_000):
                    d = d[d.la.between(min(la), max(la)) & d.lo.between(min(lo), max(lo))]
                    if not len(d): continue
                    x, y = to.transform(d.lo.to_numpy(), d.la.to_numpy()); c = np.floor(x - E0).astype(int); r = np.floor(N1 - y).astype(int)
                    ok = (c >= 0) & (c < NX) & (r >= 0) & (r < NY); k = r[ok] * NX + c[ok]; n += len(k)
                    np.add.at(S, k, d.z.to_numpy("float32")[ok]); np.add.at(C, k, 1)
            if not n: print(title, "| nothing in this window", flush=True); continue
            S, C = S.reshape(NY, NX), C.reshape(NY, NX); G = np.where(C > 0, S / np.maximum(C, 1), np.nan).astype("float32")
            if n > 100_000:                                                                       # a multibeam survey: close the pinholes
                a, w = np.where(C > 0, np.nan_to_num(G), 0).astype("float32"), (C > 0).astype("float32")
                sw = ndi.gaussian_filter(w, 1.0, truncate=2.0); sa = ndi.gaussian_filter(a, 1.0, truncate=2.0)
                near = ndi.binary_closing(np.pad(C > 0, 3), iterations=2)[3:-3, 3:-3] & (C == 0) & (sw > .02); G[near] = (sa / np.maximum(sw, 1e-6))[near]
            np.savez_compressed(f"{out}/{name}.npz", cm=np.where(np.isfinite(G), np.round(G * 100), -32768).astype("int16")); print(title, "|", name, f"{n:,} soundings here, {np.isfinite(G).mean() * NX * NY / 1e6:.2f} square km", flush=True)
