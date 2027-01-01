"""Are the 360 degree scene vectors what finds places that are alike? The likeness model learnt with them, without them, and from them alone; judged on street names it has not seen
and on the user's own four places, each left out in turn. Climate is left out throughout, because three of the four stand within a few miles of each other.
Usage: python alike_bet.py <dir> <homes.json> <bands.npz> ...    writes outputs/signals/ALIKE_BET.json"""
import json
import sys

import numpy as np

import alike as A
import alike_homes as H
import alike_parts as Q

if __name__ == "__main__":
    d = sys.argv[1]; X, cols, kn, s, bg, P, rnd = H.setup(d); nm, V = H.places(d, sys.argv[2], *sys.argv[3:]); E = np.column_stack([A.gauss(V[:, j], kn[j]) for j in range(V.shape[1])]).astype(np.float32); g = np.array([c.split(":")[0] for c in cols]); mine = [nm.index(k) for k in ("fort", "trelissick", "cotehele", "tr36rb")]; sn, rows = s.name.to_numpy(), s.row.to_numpy(); res = {}
    for lab, keep in (("with the scene vectors", np.ones(len(g), bool)), ("without them", g != "scene"), ("view from the scene vectors alone", (g == "scene") | (P != "view"))):
        r = {}; PP = np.where(keep & (P != "climate"), P, ""); M = {p: A.learn(X[rows][:, PP == p], sn, dims=Q.DIMS[p]) for p in Q.PARTS[:3]}; T = lambda Y: {p: (Y[:, PP == p] - M[p][0]) @ M[p][1] for p in M}; Zr, Ze = T(X[rnd]), T(E)
        for what, ps in (("view", ("view",)), ("view, setting and home", Q.PARTS[:3])):
            q = {}
            for i in mine: e = [k for k in mine if k != i]; f = lambda Z: sum(A.score(Z[p], Ze[p][e], M[p][2]) for p in ps); q[nm[i]] = round(float((f(Zr) >= f({p: v[[i]] for p, v in Ze.items()})[0]).mean()), 5)
            r[what] = q
        tr = [t for t in Q.trial(X, np.where(keep, P, ""), s, bg, "every name")]; r["unseen names"] = {k: {str(a): b for a, b in Q.rate(tr, np.array(w, float)).to_dict("index").items()} for k, w in (("view", (1, 0, 0, 0)), ("view, setting and home", (1, 1, 1, 0)))}
        res[lab] = r; print(lab, json.dumps({k: v for k, v in r.items() if k != "unseen names"}), {k: (v["1"]["auc"], v["3"]["auc"], v["3"]["top1"]) for k, v in r["unseen names"].items()}, flush=True)
    H.OUT.with_name("ALIKE_BET.json").write_text(json.dumps(res, indent=1))
