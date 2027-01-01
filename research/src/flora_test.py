"""Does planting seen from space (flora.py) help to say how scenic people find a place, on top of what the land, water, buildings and woods already say?

Same 107,913 photos, same 50 km squares held out, same model as scenic_camera.py. The check on luck: the same measures taken 4 km away must help less.

Usage: python flora_test.py points <cams.parquet> <mapgrid.npz> <folder>     then flora.py on points.parquet and away.parquet, then     python flora_test.py fit <folder>
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import scenic_camera as SC
import view_feel as F

OUT = Path("research/outputs/signals/FLORA.json")


def points(cams, mapgrid, D):
    d, M = SC.load(cams, mapgrid); k = (d.homes_1km > 0).to_numpy(); d, M = d[k].reset_index(drop=True), M[k]; np.save(f"{D}/M.npy", M.astype("float32")); d["id"] = np.arange(len(d))
    d[["id", "x", "y", "view_direction", "Average", "homes_300", "homes_1km"]].to_parquet(f"{D}/points.parquet"); a = np.random.default_rng(3).uniform(0, 2 * np.pi, len(d)); d.assign(x=d.x + 4000 * np.sin(a), y=d.y + 4000 * np.cos(a))[["id", "x", "y", "view_direction"]].to_parquet(f"{D}/away.parquet")


def fit(D):
    d = pd.read_parquet(f"{D}/points.parquet"); M = np.load(f"{D}/M.npy"); f, g = (pd.read_parquet(f"{D}/{n}.parquet").drop(columns="id") for n in ("flora", "flora_away")); y = d.Average.to_numpy(); rng = np.random.default_rng(7); d["block"] = (d.x // 50000).astype(int) * 100 + (d.y // 50000).astype(int)
    fold = d.block.map({b: k % 5 for k, b in enumerate(rng.permutation(d.block.unique()))}).to_numpy(); corr = lambda a, b: float(np.corrcoef(a, b)[0, 1]); around = pd.DataFrame(M.mean(1), columns=["all_" + c for c in F.NAMES]); true = pd.DataFrame(M[:, 0], columns=F.NAMES); base = pd.concat([d[["homes_300", "homes_1km"]].astype(float), around, true], axis=1)
    ahead = [c for c in f if c.startswith("ahead")]; here = [c for c in f if c not in ahead]; ever = [c for c in f if c.split("_")[0] in ("winter", "ever") or c.endswith("_winter") or c.startswith("mix_winter")]; P = {}; res = dict(photos=len(d), fits={})
    sets = dict(before=base, with_planting=pd.concat([base, f], axis=1), planting_4km_away=pd.concat([base, g.add_prefix("far_")], axis=1), planting_around=pd.concat([base, f[here]], axis=1), planting_ahead=pd.concat([base, f[ahead]], axis=1), winter_green_only=pd.concat([base, f[ever]], axis=1), planting_alone=f)
    for n, X in sets.items():
        o = np.zeros(len(d))
        for k in range(5): m = lgb.train(SC.PAR, lgb.Dataset(X[fold != k], y[fold != k]), 220); o[fold == k] = m.predict(X[fold == k])
        P[n] = o; res["fits"][n] = round(corr(o, y), 3); print(n, res["fits"][n], flush=True)
    bl = d.block.to_numpy(); ub = np.unique(bl); ix = {b: np.flatnonzero(bl == b) for b in ub}; draws = [np.concatenate([ix[k] for k in rng.choice(ub, len(ub))]) for _ in range(200)]
    for a, b in (("with_planting", "before"), ("planting_4km_away", "before"), ("with_planting", "planting_4km_away"), ("winter_green_only", "before"), ("planting_ahead", "before")): res[f"{a} over {b}"] = [round(corr(P[a], y) - corr(P[b], y), 3)] + [round(float(v), 3) for v in np.percentile([corr(P[a][s], y[s]) - corr(P[b][s], y[s]) for s in draws], [2.5, 97.5])]
    ry = pd.Series(y).rank(); band = pd.qcut(np.log1p(d.homes_1km).rank(method="first"), 30, labels=False); part = lambda v: corr(v.rank() - v.rank().groupby(band).transform("mean"), ry - ry.groupby(band).transform("mean")); res["measures"] = {c: round(part(f[c].fillna(f[c].median())), 3) for c in f}
    m = lgb.train(SC.PAR, lgb.Dataset(sets["with_planting"], y), 220); m.save_model(f"{D}/beauty_flora.txt"); m = lgb.train(SC.PAR, lgb.Dataset(base, y), 220); m.save_model(f"{D}/beauty_plain.txt")
    OUT.write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != "measures"})); print(pd.Series(res["measures"]).sort_values().to_string())


if __name__ == "__main__":
    {"points": points, "fit": fit}[sys.argv[1]](*sys.argv[2:])
