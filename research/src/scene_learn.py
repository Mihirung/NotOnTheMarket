"""A better scene vector: learnt for likeness instead of kept for variety.

scene.py keeps the components along which scenes differ most. Here a small neural network reads the whole scene (24 directions by 13 facts, upstairs and garden) and learns to tell
streets of one name from streets of another; its last layer, 24 numbers, is the vector. Judged on names it has never seen and on the user's places, view only, against the
components and against a straight-line version (linear discriminants of the whole scene).

Usage: python scene_learn.py <dir> <homes.json> <bands.npz> ...      writes outputs/signals/SCENE_LEARN.json and outputs/national/scene_net.npz
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import alike as A
import alike_homes as H
import alike_parts as Q
import scene as S

OUT = Path("research/outputs/signals/SCENE_LEARN.json"); NET = Path("research/outputs/national/scene_net.npz"); say = A.say; WIDE, DEEP = 192, 24


def raw(f):
    import national_views as N
    h = pq.read_table(f, columns=["uprn", "eye_up"]).to_pandas(); k = h.uprn.to_numpy("int64"); i = np.minimum(np.searchsorted(WANT, k), len(WANT) - 1); t = np.nonzero((WANT[i] == k) & h.eye_up.notna().to_numpy())[0]
    if not len(t): return None
    P = N.load_panos(S.NAT, N._cid(f.stem)); X, Y, _ = S.scenes(*(P[q][t] for q in ("pu_a", "pu_c", "pu_w", "pg_a", "pg_c", "pg_w"))); return i[t], np.hstack([X, Y]).astype(np.float16)


def train(X, y, seed=0, epochs=14, lr=2e-3, batch=512):
    """Two layers and a softmax over names, Adam, drop-out on the way in; plain numpy."""
    rng = np.random.default_rng(seed); k = y.max() + 1; W = [rng.normal(0, np.sqrt(2 / X.shape[1]), (X.shape[1], WIDE)), rng.normal(0, np.sqrt(1 / WIDE), (WIDE, DEEP)), rng.normal(0, .05, (DEEP, k))]; W = [w.astype(np.float32) for w in W]; b = [np.zeros(w.shape[1], np.float32) for w in W]; P = W + b; m = [np.zeros_like(p) for p in P]; v = [np.zeros_like(p) for p in P]; t = 0
    for ep in range(epochs):
        o = rng.permutation(len(X)); tot = 0.; rate = lr * (1 - ep / epochs) + 1e-4
        for a in range(0, len(o) - batch + 1, batch):
            i = o[a:a + batch]; x = X[i] * (rng.random((batch, X.shape[1]), np.float32) > .2) / .8; h = x @ P[0] + P[3]; r = np.maximum(h, 0); z = np.tanh(r @ P[1] + P[4]); q = z @ P[2] + P[5]; q -= q.max(1, keepdims=True); e = np.exp(q); e /= e.sum(1, keepdims=True); tot -= np.log(e[np.arange(batch), y[i]] + 1e-9).mean(); e[np.arange(batch), y[i]] -= 1; e /= batch
            gz = (e @ P[2].T) * (1 - z * z); gr = (gz @ P[1].T) * (h > 0); G = [x.T @ gr, r.T @ gz, z.T @ e, gr.sum(0), gz.sum(0), e.sum(0)]; t += 1
            for j in range(6):
                g = G[j] + (1e-5 * P[j] if j < 3 else 0); m[j] = .9 * m[j] + .1 * g; v[j] = .999 * v[j] + .001 * g * g; P[j] -= rate * (m[j] / (1 - .9 ** t)) / (np.sqrt(v[j] / (1 - .999 ** t)) + 1e-8)
    say("loss", round(tot / max(1, len(o) // batch), 3), "by chance", round(float(np.log(k)), 3)); return P


def embed(P, X): return np.tanh(np.maximum(X @ P[0] + P[3], 0) @ P[1] + P[4])


def main(d, homes, *bands):
    global WANT
    t0 = time.time(); o = pd.read_parquet(d + "/own_sample.parquet", columns=["uprn", "postcode", "random"]); WANT = np.unique(o.uprn.to_numpy()); R = np.zeros((len(WANT), 2 * S.S * S.CH), np.float16)
    for i, x in H.pool(raw): R[i] = x
    say("scenes", len(R), round(time.time() - t0), "s"); at = np.searchsorted(WANT, o.uprn.to_numpy()); R = R[at]; rnd = o.random.to_numpy(); mu = R[rnd][::4].astype(np.float32).mean(0); sd = R[rnd][::4].astype(np.float32).std(0) + .5; X = ((R - mu) / sd).astype(np.float32); del R
    g = pd.read_parquet(d + "/grain.parquet", columns=["postcode", "x", "y", "uprn", "street"]); s = A.kinds(g); pos = pd.Series(np.arange(len(o)), index=o.uprn); pos = pos[~pos.index.duplicated()]; s["row"] = pos.reindex(g.uprn.to_numpy()[s.row.to_numpy()]).to_numpy(); s = s[s.row.notna()].copy(); s["row"] = s.row.astype(int); nm, rows, big = s.name.to_numpy(), s.row.to_numpy(), s.big.to_numpy(); b = np.random.default_rng(9).choice(np.nonzero(rnd)[0], 6000, replace=False); gb = pd.Series((g.x // 100000).astype(int) * 100 + (g.y // 100000).astype(int)).set_axis(g.postcode); gb = gb[~gb.index.duplicated()].reindex(o.postcode.to_numpy()[b]).fillna(-1).to_numpy()
    comp = np.hstack([((X[:, :312] * sd[:312] + mu[:312] - (m := dict(np.load(S.MODEL)))["umu"]) / m["usd"]) @ m["ue"] / np.sqrt(m["uv"]), ((X[:, 312:] * sd[312:] + mu[312:] - m["gmu"]) / m["gsd"]) @ m["ge"] / np.sqrt(m["gv"])]).astype(np.float32); B = {k: v for f in bands for k, v in np.load(f).items()}; J = json.load(open(homes)); mine = []
    for h in J:
        if h["key"] not in ("fort", "trelissick", "cotehele", "tr36rb"): continue
        if h["key"] + "_ua" in B: x = np.hstack(S.scenes(*(B[f"{h['key']}_{q}"][None] for q in ("ua", "uc", "uw", "ga", "gc", "gw")))[:2])[0]
        else:
            f = S.NAT / "cells" / f"{int(h['x'] // 10000)}_{int(h['y'] // 10000)}.parquet"; c = pq.read_table(f, columns=["x", "y", "uprn", "eye_up"]).to_pandas(); c = c[c.eye_up.notna()]; WANT = np.array([c.uprn.to_numpy("int64")[np.argmin(np.hypot(c.x - h["x"], c.y - h["y"]))]]); x = raw(f)[1][0].astype(np.float32)
        mine.append((h["key"], x))
    M = np.array([x for _, x in mine]); Xm = ((M - mu) / sd).astype(np.float32); Cm = np.hstack([((M[:, :312] - m["umu"]) / m["usd"]) @ m["ue"] / np.sqrt(m["uv"]), ((M[:, 312:] - m["gmu"]) / m["gsd"]) @ m["ge"] / np.sqrt(m["gv"])]).astype(np.float32); u = np.sort(np.unique(nm)); res = {k: [] for k in ("components", "straight line", "network")}; rng = np.random.default_rng(1); f4 = dict(zip(rng.permutation(u), np.arange(len(u)) % 3)); fold = np.array([f4[q] for q in nm]); say("ready", round(time.time() - t0), "s")
    for k in range(2):
        tr = fold != k; y = np.unique(nm[tr], return_inverse=True)[1]; P = train(X[rows[tr]], y, k); net = embed(P, X); V = {"components": comp, "straight line": X, "network": net}
        for lab, Z in V.items():
            mm, T, psi = A.learn(Z[rows[tr]], nm[tr], dims=16, ridge=.03 if lab != "straight line" else .1); Zs, Zb = (Z[rows] - mm) @ T, (Z[b] - mm) @ T; r2 = np.random.default_rng(5)
            for q in r2.permutation(u[[f4[v] == k for v in u]])[:250]:
                i = np.nonzero(nm == q)[0]
                for n in (1, 3):
                    e = r2.choice(i, n, replace=False); t = i[~np.isin(big[i], big[e])]; w = ~np.isin(gb, big[e])
                    if len(t) < 6: continue
                    z = np.sort(A.score(Zb[w], Zs[e], psi)); a = np.searchsorted(z, A.score(Zs[t], Zs[e], psi)) / len(z); res[lab].append((n, a.mean(), (a > .99).mean(), (a > .9).mean()))
            say(k, lab, pd.DataFrame(res[lab], columns=["n", "auc", "top1", "top10"]).groupby("n").mean().round(4).to_dict("index"), round(time.time() - t0), "s")
    full = {k: pd.DataFrame(v, columns=["n", "auc", "top1", "top10"]).groupby("n").mean().round(4).to_dict("index") for k, v in res.items()}; P = train(X[rows], np.unique(nm, return_inverse=True)[1], 9); np.savez(NET, mu=mu, sd=sd, W0=P[0], W1=P[1], b0=P[3], b1=P[4])
    for lab, Z, E in (("components", comp, Cm), ("straight line", X, Xm), ("network", embed(P, X), embed(P, Xm))):
        mm, T, psi = A.learn(Z[rows], nm, dims=16, ridge=.03 if lab != "straight line" else .1); Zr, Ze = (Z[rnd] - mm) @ T, (E - mm) @ T; q = {}
        for i in range(len(mine)): e = [j for j in range(len(mine)) if j != i]; q[mine[i][0]] = round(float((A.score(Zr, Ze[e], psi) >= A.score(Ze[[i]], Ze[e], psi)[0]).mean()), 5)
        full[lab]["places"] = q; say(lab, q)
    OUT.write_text(json.dumps({k: {str(a): b for a, b in v.items()} for k, v in full.items()}, indent=1)); say("finished", round(time.time() - t0), "s")


if __name__ == "__main__": main(*sys.argv[1:])
