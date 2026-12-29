"""Second step of like_this_house.py: map measures for the shortlist, then the ranking.

Adds what the outlooks alone cannot say: metres to the shore, homes in sight
across the water, homes in front between the house and the water, and whether
the building stands alone. 
The national outlooks use one eye point per home. Where the chosen house has
been measured properly from its own windows, its profile (bearing, water, sea,
across) can be given as well: every home is then scored against both pictures
of the house and the two scores are averaged.
Usage: python like_this_house_rank.py <like.parquet> <x> <y> <out.parquet> [profile.csv]
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely
from scipy.spatial import cKDTree

OS = Path("research/data/osmap/cells")
B = np.arange(0, 360, 3.0)


def gap(a, b):
    return np.abs((a - b + 180) % 360 - 180)


# measure: (weight, tolerance). A difference of one tolerance on everything would score 61 out of 100.
MEASURES = {
    "water": (3, .07), "sea": (2, .05), "across": (2, .08), "faces": (1.5, 30), "ground": (2, 12), "shore_m": (2, 90),
    "castle": (3, 1), "light": (.7, 1), "town": (2, .8), "front": (1.5, .8), "alone": (1.5, 1), "homes": (2, 1), "single": (1, 1), "u_open": (1, .12), "u_longest_km": (.7, 10)}


def first_pass(h, f):
    d = pd.DataFrame(index=h.index)
    for c in ("water", "sea", "across", "ground", "u_open", "u_longest_km"):
        d[c] = (h[c] - f[c]) / MEASURES[c][1]
    d["faces"] = gap(h.faces, f.faces) / MEASURES["faces"][1]
    d["castle"] = np.where(h.castle_m.notna(), 0, 1.5); d["light"] = np.where(h.light_m.notna(), 0, 1)
    d["single"] = (h.storeys - f.storeys).abs().clip(upper=1.5)
    return d


def total(d):
    w = np.array([MEASURES[c][0] for c in d.columns])
    q = np.clip(d.to_numpy(float), -4, 4) ** 2
    return 100 * np.exp(-0.5 * (q * w).sum(1) / w.sum())


def layer(cell, name):
    fs = sorted((OS / cell).glob(f"{name}_*.parquet"))
    return pd.concat([gpd.read_parquet(p) for p in fs]) if fs else None


def around(cell, name, k=1):
    a, b = map(int, cell.split("_"))
    g = [layer(f"{i}_{j}", name) for i in range(a - k, a + k + 1) for j in range(b - k, b + k + 1) if (OS / f"{i}_{j}").exists()]
    g = [x for x in g if x is not None and len(x)]
    return np.concatenate([np.asarray(x.geometry.array) for x in g]) if g else np.array([])


def map_measures(h, pos):
    out = []
    lm = pd.read_parquet("research/data/landmarks/national_landmarks.parquet"); lm = lm[lm.kind == "castle"]
    for cell, g in h.groupby("file"):
        tide = shapely.STRtree(np.concatenate([around(cell, "TidalWater"), around(cell, "Foreshore")]))
        bl = np.concatenate([around(cell, "Building", 0), around(cell, "ImportantBuilding", 0)]); bt = shapely.STRtree(bl)
        a, b = map(int, cell.split("_"))
        near = pos[(pos.x > a * 10_000 - 7000) & (pos.x < a * 10_000 + 17_000) & (pos.y > b * 10_000 - 7000) & (pos.y < b * 10_000 + 17_000)]
        xy = near[["x", "y"]].to_numpy(float); t = cKDTree(xy)
        sight = pd.read_parquet(f"research/outputs/national/cells/{cell}_sight.parquet", columns=["hid", "lid", "dist_m"])
        sight = sight[(sight.dist_m < 1500) & sight.hid.isin(g.hid)].merge(lm[["lid", "name", "e", "n"]], on="lid")
        sight["on_shore"] = [shapely.Point(a_, b_).distance(tide.geometries[tide.nearest(shapely.Point(a_, b_))]) < 200 for a_, b_ in zip(sight.e, sight.n)]
        for i, r in g.iterrows():
            c = sight[sight.hid == r.hid]
            toward = gap(np.degrees(np.arctan2(c.e - r.e, c.n - r.n)) % 360, r.faces) < 80 if len(c) else np.array([], bool)
            good = c[c.on_shore & toward].sort_values("dist_m")
            cas_m, cas = (good.dist_m.iloc[0], good.name.iloc[0]) if len(good) else (np.nan, "")
            p = shapely.Point(r.e, r.n)
            shore = p.distance(tide.geometries[tide.nearest(p)])
            k = bt.nearest(p); own = bl[k] if bl[k].distance(p) < 6 else None
            j = np.array(t.query_ball_point((r.e, r.n), 6000)); v = xy[j] - (r.e, r.n); dist = np.hypot(*v.T); br = np.degrees(np.arctan2(v[:, 0], v[:, 1])) % 360
            ray = np.round(br / 3).astype(int) % 120
            seen = np.array(list(r.rays))                      # directions with water in sight and land beyond it
            town = int(((dist > max(700, shore + 300)) & (dist < 6000) & seen[ray]).sum())
            front = int(((dist > 12) & (dist < 100) & (gap(br, r.faces) < 60)).sum())
            nb = bl[bt.query(p.buffer(40), predicate="intersects")]
            alone = own is not None and not any(o is not own and own.distance(o) < 0.5 for o in nb)
            k = t.query_ball_point((r.e, r.n), 40)
            homes = int(shapely.contains_xy(own.buffer(1), xy[k]).sum()) if own is not None else 0
            out.append((i, shore, town, front, alone, own.area if own is not None else np.nan, homes, cas_m, cas))
    return pd.DataFrame(out, columns=["i", "shore_m", "town_n", "front_n", "alone", "own_m2", "homes", "cas_m", "cas"]).set_index("i")


if __name__ == "__main__":
    import sys as _s
    _s.path.insert(0, "research/src")
    import like_this_house as L
    import national_views as N
    h = pd.read_parquet(_s.argv[1]); X, Y = int(_s.argv[2]), int(_s.argv[3])
    me = h.index[(h.x == X) & (h.y == Y)][0]; f = h.loc[me]
    h["km_away"] = np.hypot(h.e - f.e, h.n - f.n) / 1000
    targets = [f]
    if len(_s.argv) > 5:
        q = pd.read_csv(_s.argv[5]); a = np.radians(q.b[q.water]); g = f.copy()
        g["water"], g["sea"], g["across"] = q.water.mean(), q.sea.mean(), q.across.mean()
        g["faces"] = np.degrees(np.arctan2(np.sin(a).sum(), np.cos(a).sum())) % 360
        g["own_rays"] = q.across.to_numpy(); targets.append(g)
    ok = (h.n_uprn == 1) & (h.km_away > 10) & h.has_garden
    firsts = [total(first_pass(h, t)) for t in targets]; h["first"] = firsts[0]
    pick = set().union(*[set(pd.Series(v, h.index)[ok].nlargest(4000).index) for v in firsts])
    s = pd.concat([h.loc[[me]], h.loc[sorted(pick)]])
    rays = {}
    for file, g in s.groupby("file"):
        P = N.load_panos(L.NAT, N._cid(file))
        w = P["pu_w"][g.hid.to_numpy()]; a = L.V.decode_angles(P["pu_a"][g.hid.to_numpy()])
        hi = np.where(w[:, 1] == 255, np.nan, L.V.decode_angles(w[:, 1])); top = a.max(1)
        rays.update(zip(g.index, np.isfinite(hi) & (hi < top - 0.12)))
    s["rays"] = pd.Series(rays)
    pos = pd.read_parquet("research/data/ew_positions.parquet", columns=["x", "y"])
    m = map_measures(s, pos); s = s.join(m)
    for n, t in enumerate(targets):
        f = s.loc[me].copy()
        for c in ("water", "sea", "across", "faces"):
            f[c] = t[c]
        if n:                                                                        # homes across the water in the directions its windows really see
            v = pos[(np.abs(pos.x - X) < 6000) & (np.abs(pos.y - Y) < 6000)].to_numpy(float) - (f.e, f.n)
            r = np.hypot(*v.T); k = np.round(np.degrees(np.arctan2(v[:, 0], v[:, 1])) % 360 / 3).astype(int) % 120
            f["town_n"] = int(((r > 700) & (r < 6000) & t["own_rays"][k]).sum()); print("homes across the water from its windows:", f.town_n)
        d = first_pass(s, f)
        d["castle"] = np.where(s.cas_m.notna(), np.abs(np.log2(s.cas_m.fillna(140) / f.cas_m)) / 3, 1.5)   # a castle on the shore, on the side the view faces
        d["shore_m"] = (s.shore_m - f.shore_m) / MEASURES["shore_m"][1]
        d["town"] = (np.log10(s.town_n + 10) - np.log10(f.town_n + 10)) / MEASURES["town"][1] * 2
        d["front"] = np.log1p(s.front_n).sub(np.log1p(f.front_n)) / MEASURES["front"][1]
        d["homes"] = np.where(s.homes <= 1, 0, 2)                                    # a house, not flats
        d["alone"] = np.where(s.alone == f.alone, 0, 1.5)
        s[f"like{n}"] = total(d); s = s.join(d.add_prefix(f"d{n}_"))
    s["like"] = s[[f"like{n}" for n in range(len(targets))]].mean(axis=1); s = s.sort_values("like", ascending=False)
    s["rays"] = [("".join("1" if v else "0" for v in r)) for r in s.rays]
    s.to_parquet(_s.argv[4])
    pd.set_option("display.width", 250)
    print(s.loc[[me], ["ground", "shore_m", "town_n", "front_n", "alone", "own_m2", "homes", "cas_m", "cas"]].to_string())
    print(s[["like"] + [f"like{n}" for n in range(len(targets))] + ["postcode", "x", "y", "ground", "storeys", "water", "sea", "across", "faces", "shore_m", "cas_m", "cas", "light_m", "town_n", "front_n", "alone", "own_m2", "homes"]].head(60).round(2).to_string(index=False))
