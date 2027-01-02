"""Does the building itself (its own outline, form, age, floor area and rooms, and the rooms guessed from them) make "homes like these" better? Added as a sixth part to alike_homes.py's
five and tried two ways: on street names never seen, and on the hand-picked kinds of place in alike_human.py.

Usage: python alike_building.py <dir> <plans dir> [names|human|fit]     needs <dir>/own_sample.parquet and own_building.parquet     -> outputs/signals/ALIKE_BUILDING_<which>.json"""
import json
import sys

import numpy as np
import pandas as pd

import alike as A
import alike_homes as H
import alike_human as U
import alike_parts as Q
import building as B

PLAIN = ["outline", "long", "short", "square", "corners", "wings", "sharing", "share", "gap", "floor", "rooms", "room_size", "age", "flat", "bungalow", "detached", "semi", "end", "mid", "floors_deep"]; GUESS = ["open_kitchen", "wc", "ensuite", "utility", "study", "two_living"]; BASE = (1, 1, 1, 1, 1.6); DIM = 5; MODEL = "research/outputs/national/alike_building.npz"


def guess(plans, F):
    """The chance of each kind of room, learnt from homes whose agents described them (layout_english.py)."""
    from sklearn.ensemble import RandomForestClassifier
    c = B.SHAPE + B.LASER + B.PAPER; t = pd.read_parquet(plans + "/read.parquet"); t = t[t.uprn > 0].drop_duplicates("uprn"); b = pd.read_parquet(plans + "/building.parquet").drop_duplicates("uprn"); t = t[["uprn"] + GUESS].merge(b, on="uprn"); X = t[c].fillna(-1); Z = F[c].fillna(-1)
    return pd.DataFrame({k: RandomForestClassifier(200, min_samples_leaf=6, max_features=.4, random_state=1, n_jobs=3).fit(X, t[k] > 0).predict_proba(Z)[:, 1].astype(np.float32) for k in GUESS})


def setup(d, plans):
    X, cols, kn, s, bg, P, rnd = H.setup(d); u = pd.read_parquet(d + "/own_sample.parquet", columns=["uprn"]).uprn.to_numpy("int64"); F = pd.read_parquet(d + "/own_building.parquet").reindex(u).reset_index(drop=True); F = pd.concat([F, guess(plans, F).where(F.outline.notna())], axis=1)
    V = F[PLAIN + GUESS].to_numpy(np.float32); k2 = np.array([np.nanquantile(V[rnd, j], np.linspace(0, 1, A.KNOTS)) for j in range(V.shape[1])], np.float32); G = np.column_stack([A.gauss(V[:, j], k2[j]) for j in range(V.shape[1])]).astype(np.float32); return X, kn, s, bg, P, rnd, G, k2


def sets(P):
    n = len(PLAIN); return {"building": np.r_[np.zeros(len(P), bool), np.arange(n + len(GUESS)) < n], "building with guessed rooms": np.r_[np.zeros(len(P), bool), np.ones(n + len(GUESS), bool)]}


def table(R, w): return pd.DataFrame([(q, n, (p := np.searchsorted(z := np.sort(r @ w), a @ w) / len(z)).mean(), (p > .99).mean(), (p > .9).mean()) for q, n, a, r in R], columns=["name", "n", "auc", "top1", "top10"])


def names(d, plans):
    X, kn, s, bg, P, rnd, G, k2 = setup(d, plans); XX = np.hstack([X, G]); res = {}
    for lab, m in sets(P).items():
        PP = np.r_[P.astype(object), np.full(G.shape[1], "")]; PP[m] = "building"; Q.PARTS = tuple(H.Q.PARTS[:5]) + ("building",); Q.DIMS["building"] = 8; R = Q.trial(XX, PP, s, bg, "every name", seeds=(1, 2)); old = table(R, np.array(BASE + (0,)))
        for w in (.5, 1., 1.6):
            new = table(R, np.array(BASE + (w,)))
            for n in (1, 3): a, b = old[old.n == n], new[new.n == n]; D = (b[["auc", "top1", "top10"]].to_numpy() - a[["auc", "top1", "top10"]].to_numpy()); res[f"{lab}, weight {w}, {n} given"] = dict(before=a[["auc", "top1", "top10"]].mean().round(4).tolist(), after=b[["auc", "top1", "top10"]].mean().round(4).tolist(), gain_over_error=[round(float(v), 1) for v in D.mean(0) / (D.std(0) / len(D) ** .5)], names=len(D)); print(lab, w, n, res[f"{lab}, weight {w}, {n} given"], flush=True)
        t = table(R, np.eye(6)[5]); res[lab + " alone"] = t.groupby("n")[["auc", "top1", "top10"]].mean().round(4).T.to_dict(); print(lab, "alone", res[lab + " alone"], flush=True)
    return res


def human(d, plans):
    X, kn, s, bg, P, rnd, G, k2 = setup(d, plans); nm = s.name.to_numpy(); rows = s.row.to_numpy(); g, M = U.members(d); V = U.raw(d, M, g); u = g.uprn.to_numpy("int64")[M.row.to_numpy()]; ok = np.isfinite(V[:, 0]); M, V, u = M[ok].reset_index(drop=True), V[ok], u[ok]
    F = B.facts(np.unique(u), 3).reindex(u).reset_index(drop=True); F = pd.concat([F, guess(plans, F)], axis=1); hg = np.column_stack([A.gauss(F[c].to_numpy(np.float32), k2[j]) for j, c in enumerate(PLAIN + GUESS)]); hx = np.column_stack([A.gauss(V[:, j], kn[j]) for j in range(V.shape[1])]); r = np.nonzero(rnd)[0][::4]; res = {}
    Zs, Zr, psi = [], [], []
    for p in H.Q.PARTS[:5]: mu, T, q = A.learn(X[rows][:, P == p], nm, dims=Q.DIMS[p]); Zs.append((hx[:, P == p] - mu) @ T); Zr.append((X[r][:, P == p] - mu) @ T); psi.append(q)
    for lab, m in {"none": None, **sets(P)}.items():
        zs, zr, ps = list(Zs), list(Zr), list(psi)
        if m is not None: c = m[len(P):]; mu, T, q = A.learn(G[rows][:, c], nm, dims=8); zs.append((hg[:, c] - mu) @ T); zr.append((G[r][:, c] - mu) @ T); ps.append(q)
        cut = np.cumsum([0] + [z.shape[1] for z in zs]); zs, zr = np.hstack(zs), np.hstack(zr)
        for w in ((0,) if m is None else (.5, 1., 1.6)):
            W = BASE + (() if m is None else (w,)); f = lambda Z, E: sum(W[k] * A.score(Z[:, cut[k]:cut[k + 1]], E[:, cut[k]:cut[k + 1]], ps[k]) for k in range(len(W))); q = U.rate(f, M, zs, zr); res[f"{lab} {w}"] = q; print(lab, w, {k: [v[1], v[3]] for k, v in q.items()}, "| mean in top 1%", round(np.mean([v[1][1] for v in q.values()]), 3), round(np.mean([v[3][1] for v in q.values()]), 3), flush=True)
    return res


def fit(d, plans):
    """The part as the page uses it: the five strongest directions, guessed rooms included, at half weight. Learnt on every name, and tried on names held back."""
    X, kn, s, bg, P, rnd, G, k2 = setup(d, plans); nm = s.name.to_numpy(); rows = s.row.to_numpy(); mu, T, psi = A.learn(G[rows], nm, dims=DIM); np.savez(MODEL, cols=np.array(PLAIN + GUESS), knots=k2, mu=mu, T=T, psi=psi); print("psi", psi.round(2), flush=True)
    PP = np.r_[P.astype(object), np.full(G.shape[1], "building")]; Q.PARTS = tuple(H.Q.PARTS[:5]) + ("building",); Q.DIMS["building"] = DIM; R = Q.trial(np.hstack([X, G]), PP, s, bg, "every name", seeds=(1, 2)); old, new = (table(R, np.array(BASE + (w,))) for w in (0, .5)); res = {}
    for n in (1, 3): a, b = old[old.n == n], new[new.n == n]; D = b[["auc", "top1", "top10"]].to_numpy() - a[["auc", "top1", "top10"]].to_numpy(); res[f"{n} given"] = dict(before=a[["auc", "top1", "top10"]].mean().round(4).tolist(), after=b[["auc", "top1", "top10"]].mean().round(4).tolist(), gain_over_error=[round(float(v), 1) for v in D.mean(0) / (D.std(0) / len(D) ** .5)], names=len(D))
    print(res, flush=True); return res


def encode(F, plans):
    """Building facts (building.py) -> the part's numbers, stored as alike_homes.py stores the others."""
    m = np.load(MODEL); F = pd.concat([F, guess(plans, F).where(F.outline.notna())], axis=1); X = np.column_stack([A.gauss(F[str(c)].to_numpy(np.float32), m["knots"][j]) for j, c in enumerate(m["cols"])]); return np.clip(np.round(128 + H.STEP * (X - m["mu"]) @ m["T"]), 0, 255).astype(np.uint8)


if __name__ == "__main__": w = sys.argv[3]; json.dump(dict(names=names, human=human, fit=fit)[w](sys.argv[1], sys.argv[2]), open(f"research/outputs/signals/ALIKE_BUILDING_{w}.json", "w"), indent=1)
