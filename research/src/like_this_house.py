"""Homes across England and Wales whose setting is most like one chosen house.

Everything is measured from the house-by-house view results already made for
every home (research/outputs/national), so the chosen house and the homes it is
compared with are measured the same way. Each home gets thirteen measures of
what makes a place above an estuary mouth special; the difference on each is
divided by a set tolerance, weighted, and combined into one likeness out of 100.

Usage: python like_this_house.py <tidal.parquet> <x> <y> <out.parquet>
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "research/src")
import national_views as N  # noqa: E402
import views2 as V  # noqa: E402

NAT = "research/outputs/national"
B = np.arange(0, 360, 3.0)                       # the 120 directions in each stored outlook
FAR = [2500, 8000, 30001]


def outlook(P, i):
    """What each home sees round the circle, from its stored outlook."""
    a = V.decode_angles(P["pu_a"][i]) if hasattr(V, "decode_angles") else P["pu_a"][i]
    w = P["pu_w"][i]
    lo = np.where(w[:, 0] == 255, np.nan, V.decode_angles(w[:, 0])); hi = np.where(w[:, 1] == 255, np.nan, V.decode_angles(w[:, 1]))
    run = np.maximum.accumulate(a, axis=1)       # nearest band outwards: the skyline so far
    sees_w = np.isfinite(hi)
    # the far band whose land rises above everything nearer
    new = np.concatenate([run[:, :1] * 0 - 99, run[:, 1:] - run[:, :-1]], axis=1) > 0.02
    top = run[:, -1]
    open_sea = sees_w & (hi >= top - 0.12)       # water right up to the skyline: open sea
    far_land = sees_w & ~open_sea & (hi < top - 0.12) & new[:, 4:].any(axis=1)   # water, then land beyond 800 m
    rad = np.radians(B)
    def heading(m):
        s = (m * np.sin(rad)).sum(1); c = (m * np.cos(rad)).sum(1)
        return np.degrees(np.arctan2(s, c)) % 360, np.hypot(s, c) / np.maximum(m.sum(1), 1)
    hw, cw = heading(sees_w)
    return pd.DataFrame(dict(water=sees_w.mean(1), sea=open_sea.mean(1), across=far_land.mean(1), faces=hw, together=cw,
                             drop=-np.nanmin(np.where(np.isfinite(lo), lo, np.nan), axis=1, initial=0)))


def all_outlooks(h):
    out = []
    for f, g in h.groupby("file"):
        cid = N._cid(f)
        full = pd.read_parquet(f"{NAT}/cells/{f}.parquet", columns=["x", "y"]).reset_index(drop=True)
        key = pd.Series(full.index.to_numpy(), index=full.x.to_numpy(np.int64) * 10_000_000 + full.y.to_numpy(np.int64))
        i = key[~key.index.duplicated()].reindex(g.x.to_numpy(np.int64) * 10_000_000 + g.y.to_numpy(np.int64)).to_numpy(int)
        o = outlook(N.load_panos(NAT, cid), i); o.index = g.index; o["hid"] = i
        s = pd.read_parquet(f"{NAT}/cells/{f}_sight.parquet"); s = s[s.hid.isin(i)]
        s = s.merge(LM, on="lid")
        by = s.assign(castle=(s.kind == "castle") & (s.dist_m < 1500), light=s.kind.eq("lighthouse"), cas_any=s.kind.eq("castle"))
        c = by[by.castle].groupby("hid").dist_m.min(); l = by[by.light].groupby("hid").dist_m.min(); k = by[by.cas_any].groupby("hid").size()
        o["castle_m"] = o.hid.map(c); o["light_m"] = o.hid.map(l); o["castles"] = o.hid.map(k).fillna(0)
        out.append(o)
    return h.join(pd.concat(out))


LM = pd.read_parquet("research/data/landmarks/national_landmarks.parquet", columns=["lid", "name", "kind"])
if __name__ == "__main__":
    h = pd.read_parquet(sys.argv[1]); r = all_outlooks(h); r.to_parquet(sys.argv[4])
    print(r[(r.x == int(sys.argv[2])) & (r.y == int(sys.argv[3]))].T.to_string())
