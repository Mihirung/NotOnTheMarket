"""Rated photographs judged by what the camera was pointed at (the user's point, 1 January 2027: the direction can be known).

Geograph records where the photographer stood and which way they faced. Every measure is taken from there, along that direction, and the same is done
facing the opposite way. If the direction means anything, the true one must follow people's scores and the opposite one must not add to what the
place itself says. Judged on 50 km squares not seen in the fit.

Usage: python scenic_camera.py <cams.parquet> <mapgrid.npz>
"""
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

import scenic_check as C
import view_feel as F

OUT = Path("research/outputs/signals/SCENIC_CAMERA.json")
PAR = dict(objective="l2", learning_rate=.07, num_leaves=24, min_data_in_leaf=120, feature_fraction=.6, bagging_fraction=.7, bagging_freq=1, verbose=-1, seed=7, num_threads=4)


def load(cams, mapgrid):
    d = pd.read_parquet(cams); d = d[(d.view_direction >= 0) & (d.viewpoint_grlen.astype(int) >= 6) & (d.n < 655000)].reset_index(drop=True); d["x"], d["y"] = d.viewpoint_eastings.astype(float), d.viewpoint_northings.astype(float)
    d = d[(np.hypot(d.x - d.e, d.y - d.n) < 3000) & d.x.between(75000, 660000) & d.y.between(5000, 655000)].reset_index(drop=True); G = F.grids(mapgrid); t = time.time(); k = np.round(d.view_direction.to_numpy() / 3).astype(int)
    M = F.measure(d.x, d.y, np.full(len(d), 1.7), None, np.c_[k, k + 60, k + 30, k - 30], G); print(len(d), "photos measured in", round(time.time() - t), "s", flush=True)
    xy = pq.read_table("research/data/ew_positions.parquet", columns=["x", "y"]).to_pandas().to_numpy(np.float32); tr = cKDTree(xy); p = d[["x", "y"]].to_numpy(); d["homes_300"] = tr.query_ball_point(p, 300, return_length=True, workers=4); d["homes_1km"] = np.minimum(tr.query_ball_point(p, 1000, return_length=True, workers=4), 20000)
    return d, M


def main(cams, mapgrid):
    d, M = load(cams, mapgrid); d = d[d.homes_1km > 0]; M = M[d.index]; d = d.reset_index(drop=True); y = d.Average.to_numpy(); rng = np.random.default_rng(7); d["block"] = (d.x // 50000).astype(int) * 100 + (d.y // 50000).astype(int)
    around = pd.DataFrame(M.mean(1), columns=["all_" + c for c in F.NAMES]); true = pd.DataFrame(M[:, 0], columns=F.NAMES); wrong = pd.DataFrame(M[:, 1], columns=F.NAMES); crowd = d[["homes_300", "homes_1km"]].astype(float)
    fold = d.block.map({b: k % 5 for k, b in enumerate(rng.permutation(d.block.unique()))}).to_numpy(); corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])

    def oof(X):
        o = np.zeros(len(d))
        for k in range(5): m = lgb.train(PAR, lgb.Dataset(X[fold != k], y[fold != k]), 220); o[fold == k] = m.predict(X[fold == k])
        return o
    sun = pd.DataFrame(dict(into_sun=-np.cos(np.radians(d.view_direction)), west=-np.sin(np.radians(d.view_direction)))); place = pd.concat([crowd, around], axis=1)
    sets = dict(crowding=crowd, place=place, wrong_way=pd.concat([place, wrong], axis=1), true_way=pd.concat([place, true], axis=1), no_command=pd.concat([place.drop(columns=["all_" + c for c in F.COMMAND]), true.drop(columns=F.COMMAND)], axis=1), command_alone=true[F.COMMAND], true_and_sun=pd.concat([place, true, sun], axis=1))
    rel = C.halves(d.Votes, rng); res = dict(photos=len(d), reliability=round(float(rel), 3), fits={}); P = {}
    for n, X in sets.items(): P[n] = oof(X); res["fits"][n] = dict(corr=round(corr(P[n], y), 3), of_what_is_possible=round(corr(P[n], y) / np.sqrt(rel), 3)); print(n, res["fits"][n], flush=True)
    bl = d.block.to_numpy(); ub = np.unique(bl); ix = {b: np.flatnonzero(bl == b) for b in ub}; draws = [np.concatenate([ix[k] for k in rng.choice(ub, len(ub))]) for _ in range(300)]
    for a, b in (("wrong_way", "place"), ("true_way", "place"), ("true_way", "wrong_way"), ("true_way", "no_command"), ("true_and_sun", "true_way")): res[f"{a} over {b}"] = [round(corr(P[a], y) - corr(P[b], y), 3)] + [round(float(v), 3) for v in np.percentile([corr(P[a][s], y[s]) - corr(P[b][s], y[s]) for s in draws], [2.5, 97.5])]
    # one measure at a time, among places equally crowded: facing it, and facing away
    ry = pd.Series(y).rank(); band = pd.qcut(np.log1p(d.homes_1km).rank(method="first"), 30, labels=False); res["measures"] = {}
    part = lambda v: corr(v.rank() - v.rank().groupby(band).transform("mean"), ry - ry.groupby(band).transform("mean"))
    # command with hilliness held the same too
    hill = pd.qcut(around.all_height_sd.rank(method="first"), 10, labels=False); both = band * 100 + hill; hold = lambda v: corr(v.rank() - v.rank().groupby(both).transform("mean"), ry - ry.groupby(both).transform("mean"))
    for c in F.NAMES: res["measures"][c] = dict(facing=round(part(true[c]), 3), facing_away=round(part(wrong[c]), 3), facing_same_hilliness=round(hold(true[c]), 3))
    w = (true.water > .03).to_numpy(); s = np.cos(np.radians(d.view_direction.to_numpy())); res["light"] = {n: dict(photos=int((m & (np.abs(s) > .7)).sum()), into_sun=round(float((y - P["true_way"])[m & (s < -.7)].mean()), 3), sun_behind=round(float((y - P["true_way"])[m & (s > .7)].mean()), 3)) for n, m in (("all", np.ones(len(d), bool)), ("water in view", w))}
    OUT.write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k not in ("fits", "measures")})); print(pd.DataFrame(res["measures"]).T.sort_values("facing", ascending=False).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:3])
