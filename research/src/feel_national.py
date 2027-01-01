"""Beauty, as people score it, for homes across England and Wales.

fit   <cams> <mapgrid> <model.txt>                     learns from rated photographs with a known camera place and direction
homes <model.txt> <mapgrid> <out folder> [per postcode]  every home (0) or so many a postcode: twelve directions from the upstairs windows, held down by
                                                       what the 1 m survey shows within 250 m; keeps the best direction, its measures and the average
table <out folder>                                     averages by postcode -> research/data/signals/feel_postcode.parquet
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

import national_views as N
import scenic_camera as S
import view_feel as F
import views2 as V

NAT = "research/outputs/national"
COLS = ["homes_300", "homes_1km"] + ["all_" + c for c in F.NAMES] + F.NAMES
KEEP = F.NAMES


def fit(cams, mapgrid, path):
    d, M = S.load(cams, mapgrid); ok = (d.homes_1km > 0).to_numpy(); d, M = d[ok], M[ok]
    X = np.c_[d[["homes_300", "homes_1km"]].to_numpy(float), M.mean(1), M[:, 0]]; m = lgb.train({**S.PAR, "num_leaves": 20, "learning_rate": .08}, lgb.Dataset(X, d.Average.to_numpy()), 160); m.save_model(path); print("fitted on", len(d))


def load(f, per, rng):
    h = pq.read_table(f, columns=["x", "y", "postcode", "postcode_nearest", "ground", "eye_up"]).to_pandas(); h["postcode"] = h.postcode.where(h.postcode.notna(), h.postcode_nearest); h["row"] = np.arange(len(h)); h = h[h.eye_up.notna() & h.postcode.notna()]
    if per: h = h.iloc[rng.permutation(len(h))].groupby("postcode", sort=False).head(per).sort_values("row")
    P = N.load_panos(NAT, N._cid(f.stem)); near = V.decode_angles(P["pu_a"][h.row.to_numpy()][:, :3].max(1)); return h.drop(columns="postcode_nearest").reset_index(drop=True), near


def homes(model, mapgrid, out, per=3):
    per = int(per); out = Path(out); out.mkdir(parents=True, exist_ok=True); m = lgb.Booster(model_file=model); G = F.grids(mapgrid); G = (np.array(G[0]), np.array(G[1]), G[2], G[3]); rng = np.random.default_rng(7); t = time.time(); n = 0
    xy = pq.read_table("research/data/ew_positions.parquet", columns=["x", "y"]).to_pandas().to_numpy(np.float32); tree = cKDTree(xy); need = {"postcode", "postcode_nearest", "ground", "eye_up"}; dirs = np.arange(0, 120, 10)
    fs = [f for f in sorted(Path(NAT, "cells").glob("*.parquet")) if not f.stem.endswith("_sight") and not (out / f.name).exists() and need <= set(pq.read_schema(f).names)]
    with ThreadPoolExecutor(1) as ex:
        ahead = ex.submit(load, fs[0], per, rng) if fs else None
        for i, f in enumerate(fs):
            h, near = ahead.result(); ahead = ex.submit(load, fs[i + 1], per, rng) if i + 1 < len(fs) else None
            if not len(h): continue
            p = h[["x", "y"]].to_numpy(float); c3 = tree.query_ball_point(p, 300, return_length=True, workers=4); c1 = np.minimum(tree.query_ball_point(p, 1000, return_length=True, workers=4), 20000); parts = []
            for a in range(0, len(h), 50000):
                q = slice(a, a + 50000); M = F.measure(p[q, 0], p[q, 1], (h.eye_up - h.ground).to_numpy()[q], near[q], np.broadcast_to(dirs, (len(p[q]), 12)), G); around = (M + np.roll(M, -6, 1) + np.roll(M, -3, 1) + np.roll(M, 3, 1)) / 4
                X = np.concatenate([np.broadcast_to(np.c_[c3, c1][q][:, None], (len(M), 12, 2)), around, M], 2).reshape(-1, len(COLS)); s = m.predict(X, num_threads=4).reshape(-1, 12); b = s.argmax(1); r = np.arange(len(M))
                parts.append(pd.DataFrame(np.c_[s.max(1), s.mean(1), b * 30., M[r, b]].astype(np.float32), columns=["beauty", "beauty_mean", "best_dir"] + KEEP))
            o = pd.concat([h[["row", "x", "y", "postcode"]], pd.concat(parts, ignore_index=True)], axis=1); o["homes_300"], o["homes_1km"] = c3.astype(np.int32), c1.astype(np.int32); fl = o.columns[o.dtypes == np.float32]; o[fl] = o[fl].round(2); o.to_parquet(out / f.name, compression="zstd", index=False); n += len(h)
            if i % 100 == 99: print(i + 1, "of", len(fs), "squares", n, "homes", round(time.time() - t), "s", flush=True)
    print("done", n, "homes", round(time.time() - t), "s")


def table(out):
    d = pd.concat([pd.read_parquet(f, columns=["postcode", "beauty", "beauty_mean"] + KEEP + ["homes_300", "homes_1km"]) for f in sorted(Path(out).glob("*.parquet"))], ignore_index=True)
    g = d.groupby("postcode").mean().astype(np.float32).reset_index(); g.to_parquet("research/data/signals/feel_postcode.parquet"); print(len(g), "postcodes"); print(g.describe().T[["mean", "std", "min", "max"]].round(2).to_string())


if __name__ == "__main__":
    {"fit": fit, "homes": homes, "table": table}[sys.argv[1]](*sys.argv[2:])
