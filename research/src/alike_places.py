"""Named houses that are not in the national set (a National Trust house has no residential address): their own scene, read off draw_view.py's picture of the 1 m survey,
in the same layers the national run keeps.    Usage: python alike_places.py <homes.json> <folder with fine/> <out.npz> [key ...]"""
import json
import sys

import numpy as np

import draw_view as W
import views2 as V

KIND = {0: 3, 1: 6, 2: 1, 3: 2, 4: 3, 5: 3, 7: 3, 255: 3}                                                   # draw_view's classes -> the national run's


def bands(S, eye, px=.1, up=50., down=-17.):
    img, dep, sky, kind = W.draw(eye, S["x"], S["y"], *S["A"], *S["B"], *S["C"], *S["oc"], S["tide"], W.R1, W.R5, W.FAR, up, down, px, W.ROOF, W.WALL); H = dep.shape[0]; el = up - (np.arange(H) + .5) * px; a = np.zeros((7, 120), np.uint8); c = np.full((4, 120), 3, np.uint8); w = np.full((2, 120), 255, np.uint8)
    for r in range(120):
        for q in (int(r * 3 / px), int((r * 3 + 1.5) / px)):                                                # two rays each 3 degrees, the higher kept, as national_views does
            d, k = dep[:, q], kind[:, q]
            for b in range(7):
                m = (d > V.PANO_EDGES[b]) & (d <= V.PANO_EDGES[b + 1])
                if m.any():
                    i = np.nonzero(m)[0][0]; v = V.encode_angles(np.array([el[i]]))[0]
                    if v >= a[b, r]:
                        a[b, r] = v
                        if b < 4: c[b, r] = KIND[int(k[i])]
            m = (k == 1) & (d > 0)
            if m.any(): lo, hi = V.encode_angles(np.array([el[m].min(), el[m].max()])); w[0, r] = min(w[0, r], lo); w[1, r] = hi if w[1, r] == 255 else max(w[1, r], hi)
    return a, c, w


if __name__ == "__main__":
    O = {}
    for h in json.load(open(sys.argv[1])):
        if len(sys.argv) > 4 and h["key"] not in sys.argv[4:]: continue
        S = W.setting(h, sys.argv[2])
        for nme, e in (("u", h["eye"]), ("g", h["ground"] + 1.6)): a, c, w = bands(S, e); O[f"{h['key']}_{nme}a"], O[f"{h['key']}_{nme}c"], O[f"{h['key']}_{nme}w"] = a, c, w
        print(h["key"], "water in", int((O[f"{h['key']}_uw"][0] < 255).sum() * 3), "degrees", flush=True)
    np.savez(sys.argv[3], **O)
