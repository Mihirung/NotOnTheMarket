"""How much of a home's inside can be told from its outside? The cleanest test there is: 30,000 real homes whose every room and door is drawn.

Swiss Dwellings v3.0.0 (Archilyse, CC BY 4.0), read by stream into rooms and doors. From what shows outside or is on a certificate (floor area, width, depth, number of rooms, windows, storeys) the most similar
homes in OTHER buildings are found, and their door graph is taken as the guess. Scored by the share of typed links in common (F1), against a home at random and a home with the same number of rooms.

Usage: python research/src/layout_swiss.py <folder with swiss_rooms.parquet, swiss_doors.parquet> -> outputs/signals/LAYOUT_SWISS.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

OUT = Path("research/outputs/signals/LAYOUT_SWISS.json")
KIND = {"ROOM": "room", "BEDROOM": "room", "LIVING_ROOM": "living", "LIVING_DINING": "living", "DINING": "living", "KITCHEN": "kitchen", "KITCHEN_DINING": "kitchen", "BATHROOM": "bath", "CORRIDOR": "hall", "CORRIDORS_AND_HALLS": "hall", "LOBBY": "hall", "STOREROOM": "store", "STAIRCASE": "stairs"}


def homes(d):
    R = pd.read_parquet(d + "/swiss_rooms.parquet"); L = pd.read_parquet(d + "/swiss_doors.parquet"); R["k"] = R.kind.map(KIND); first = pd.Series(np.arange(R.home.nunique()), index=R.home.drop_duplicates()); R = R[R.k.notna() & (R.area > .8)].copy()
    key = pd.MultiIndex.from_arrays([R.home, R.i]); k = pd.Series(R.k.to_numpy(), index=key); k = k[~k.index.duplicated()]; L["ka"] = k.reindex(pd.MultiIndex.from_arrays([L.home, L.a])).to_numpy(); L["kb"] = k.reindex(pd.MultiIndex.from_arrays([L.home, L.b])).to_numpy()
    e = L[(L.kind == "DOOR") & L.ka.notna() & L.kb.notna()].copy(); e["t"] = np.where(e.ka < e.kb, e.ka + "-" + e.kb, e.kb + "-" + e.ka); G = e.groupby(["home", "t"]).size().unstack(fill_value=0); n = R.groupby(["home", "k"]).size().unstack(fill_value=0)
    x0 = (R.x - R.w / 2).groupby(R.home).min(); x1 = (R.x + R.w / 2).groupby(R.home).max(); y0 = (R.y - R.h / 2).groupby(R.home).min(); y1 = (R.y + R.h / 2).groupby(R.home).max(); w, h = x1 - x0, y1 - y0
    F = pd.DataFrame({"area": R.groupby("home").area.sum(), "wide": np.maximum(w, h), "deep": np.minimum(w, h), "rooms": n.get("room", 0) + n.get("living", 0), "windows": R.groupby("home").windows.sum(), "floors": R.groupby("home").z.nunique()}); F["fill"] = F.area / (F.wide * F.deep) / F.floors
    ok = (F.rooms >= 2) & (G.sum(1).reindex(F.index).fillna(0) >= 3) & F.area.between(25, 400); i = F.index[ok]; i = i[np.argsort(first.reindex(i).to_numpy())]; return F.loc[i], G.reindex(i).fillna(0), n.reindex(i).fillna(0)


def f1(a, b): c = np.minimum(a, b).sum(1); return 2 * c / (a.sum(1) + b.sum(1))


def main(d):
    F, G, n = homes(d); g = G.to_numpy(np.float32); rng = np.random.default_rng(3); print(len(F), "homes; links a home", g.sum(1).mean().round(1), G.sum().sort_values(ascending=False).head(10).to_dict())
    # homes in one building are often copies of one another. The file goes site by site, so each fifth held out is one unbroken stretch of it: whole sites the guess has never seen
    fold = np.arange(len(F)) * 5 // len(F); sets = {"floor area and rooms": ["area", "rooms"], "width and depth only": ["wide", "deep"], "outside shape, windows and storeys": ["wide", "deep", "fill", "windows", "floors", "area"], "all of it": ["area", "wide", "deep", "fill", "rooms", "windows", "floors"]}
    res = {"homes": len(F), "links_a_home": round(float(g.sum(1).mean()), 2)}; te = rng.choice(len(F), 6000, replace=False); S = {"a home at random": [], "same number of rooms": []} | {k: [] for k in sets}; rooms = F.rooms.to_numpy()
    Z = np.log(F.clip(lower=.5)).to_numpy(); Z = (Z - Z.mean(0)) / Z.std(0); col = list(F.columns)
    for k in range(5):
        tr = np.nonzero(fold != k)[0]; q = te[fold[te] == k]; r = rng.choice(tr, len(q)); S["a home at random"].append(f1(g[q], g[r])); by = {m: tr[rooms[tr] == m] for m in np.unique(rooms[q])}; r = np.array([rng.choice(by[m]) if len(by[m]) else rng.choice(tr) for m in rooms[q]]); S["same number of rooms"].append(f1(g[q], g[r]))
        for nme, c in sets.items():
            j = [col.index(x) for x in c]; w = np.array([3. if x == "rooms" else 1. for x in c]); N = NearestNeighbors(n_neighbors=1).fit(Z[tr][:, j] * w); i = tr[N.kneighbors(Z[q][:, j] * w)[1]]; S[nme].append(f1(g[q], g[i[:, 0]]))
    res["share of links right"] = {k: round(float(np.concatenate(v).mean()), 3) for k, v in S.items()}; print(json.dumps(res["share of links right"], indent=1))
    Y = {"kitchen open to the living room": ((n.get("kitchen", 0) == 0) | (G.get("hall-kitchen", 0) + G.get("kitchen-living", 0) + G.get("kitchen-room", 0) == 0)).astype(int), "a second bathroom": (n.get("bath", 0) >= 2).astype(int), "bathroom reached from a bedroom": (G.get("bath-room", 0) > 0).astype(int), "a bedroom reached through the living room": (G.get("living-room", 0) > 0).astype(int), "storeroom": (n.get("store", 0) > 0).astype(int)}
    out = {}; cols = {"outside": ["wide", "deep", "fill", "windows", "floors", "area"], "outside and rooms": col}
    for nme, y in Y.items():
        out[nme] = {"share": round(float(y.mean()), 2)}
        for s, c in cols.items():
            p = np.zeros(len(F))
            for k in range(5): m = HistGradientBoostingClassifier(max_iter=120, learning_rate=.08, max_leaf_nodes=20).fit(F[c][fold != k], y[fold != k]); p[fold == k] = m.predict_proba(F[c][fold == k])[:, 1]
            out[nme][s] = round(float(roc_auc_score(y, p)), 3)
        print(nme, out[nme], flush=True)
    res["told apart (0.5 is a coin toss, 1 is certain)"] = out; OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__": main(sys.argv[1])
