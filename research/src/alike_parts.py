"""Likeness in four parts: the view, the setting, the home itself and the climate. Each is learnt on its own (alike.py), so a person can say which matters most to them and
see which one made a match. (Learning the view from names that describe an outlook only, such as Cliff Road or Sea View, was tried and did worse.)

test <dir> outlook|weights        -> outputs/signals/ALIKE_PARTS.json
fit  <dir>                        -> outputs/national/alike_parts.npz

Usage: PYTHONPATH=research/src python research/src/alike_parts.py <step> <dir> [which]
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import alike as A

MODEL = Path("research/outputs/national/alike_parts.npz"); OUT = Path("research/outputs/signals/ALIKE_PARTS.json"); say = A.say
HOME = {"house:" + c for c in ("sun_jun", "sun_evening_jun", "sun_equinox", "sun_dec", "garden_clear", "plot_open", "light_front", "light_back", "light_both", "storeys", "height", "depth_m", "road_m", "garden", "n_houses")} | {"grain:near_size", "grain:near_long", "grain:gap"} | {"stock:" + c for c in ("bungalows", "flats", "terraced", "semis", "detached", "beds_1_2", "beds_4_plus", "built_pre1919", "built_1919_44", "built_1945_64", "built_1965_82", "built_1983_99", "built_2000_09", "built_2010_16")}
PARTS = ("view", "setting", "home", "climate", "age"); DIMS = dict(view=16, setting=16, home=10, climate=4, age=6)      # age: when it was built, listing, conservation area; split from home after alike_human.py
OUTLOOK = re.compile(r"\b(marine|cliff|cliffs|beach|sea|seaview|harbour|quay|quayside|esplanade|promenade|seafront|shore|coast|coastguard|bay|strand|haven|river|riverside|waterside|wharf|canal|lake|lakeside|mill|bridge|ferry|hill|hillside|mount|mountain|heights|ridge|ridgeway|cliffe|scar|fell|down|downs|vale|valley|dale|dell|combe|coombe|moor|moorland|heath|common|view|prospect|bellevue|belvedere|panorama|wood|woods|woodland|woodside|forest|copse|spinney|park|meadow|meadows|green|castle|church|fields?|marsh|island|point|head|top|bank|brow|beacon|tower)\b")


def part(c):
    g = c.split(":")[0]; return None if g == "people" else "building" if g == "building" else "age" if g == "heritage" or c.startswith("stock:built") or c == "stock:one_period" else "climate" if g == "climate" else "home" if c in HOME else "view" if g in ("scene", "feel", "house") else "setting"


def names(d):
    X, cols, kn, s, bg = A.setup(d); return X, cols, kn, s, bg, np.array([part(c) or "" for c in cols])


def ll(Z, E, psi): return A.score(Z, E, psi)


def trial(X, P, s, bg, view_from, seeds=(1,), ns=(1, 3), per=120, only=None):
    """Each part's score for unseen names: how high the real ones come among random homes, and the parts' scores themselves so that weights can be learnt."""
    nm = s.name.to_numpy(); big = s.big.to_numpy(); rows = s.row.to_numpy(); u = np.sort(s.name.unique()); look = np.array([bool(OUTLOOK.search(q)) for q in nm]); R = []
    for sd in seeds:
        rng = np.random.default_rng(sd); f = dict(zip(rng.permutation(u), np.arange(len(u)) % 4)); fold = np.array([f[q] for q in nm])
        for k in range(4):
            tr = fold != k; M = {}
            for p in PARTS: t = tr & look if p == "view" and view_from == "outlook" else tr; M[p] = A.learn(X[rows[t]][:, P == p], nm[t], dims=DIMS[p])
            Zb = {p: (X[bg[0]][:, P == p] - M[p][0]) @ M[p][1] for p in PARTS}; Zs = {p: (X[rows][:, P == p] - M[p][0]) @ M[p][1] for p in PARTS}; te = [q for q in rng.permutation(u) if f[q] == k and (only is None or only(q))][:per]
            for q in te:
                i = np.nonzero(nm == q)[0]
                for n in ns:
                    e = rng.choice(i, n, replace=False); t = i[~np.isin(big[i], big[e])]; b = ~np.isin(bg[1], big[e])
                    if len(t) < 6: continue
                    a = np.column_stack([ll(Zs[p][t], Zs[p][e], M[p][2]) for p in PARTS]); r = np.column_stack([ll(Zb[p][b], Zs[p][e], M[p][2]) for p in PARTS]); R.append((q, n, a, r))
    return R


def rate(R, w):
    o = []
    for q, n, a, r in R: z = np.sort(r @ w); pos = np.searchsorted(z, a @ w) / len(z); o.append((q, n, pos.mean(), (pos > .99).mean(), (pos > .9).mean()))
    return pd.DataFrame(o, columns=["name", "n", "auc", "top1", "top10"]).groupby("n")[["auc", "top1", "top10"]].mean().round(4)


def test(d, which):
    X, cols, kn, s, bg, P = names(d); res = {}; say({p: int((P == p).sum()) for p in PARTS})
    if which == "outlook":                                 # does learning the view from names that describe an outlook find unseen outlook names better?
        for v in ("every name", "outlook"):
            R = trial(X, P, s, bg, v, only=lambda q: bool(OUTLOOK.search(q)), per=150); t = rate(R, np.array([1., 0, 0, 0])); res["view part learnt from " + v] = t.to_dict("index"); say(v, t.to_string())
    else:
        R = trial(X, P, s, bg, "every name"); from sklearn.linear_model import LogisticRegression
        half = {q: i % 2 for i, q in enumerate(sorted({r[0] for r in R}))}; W = []
        for h in (0, 1):
            Q = [r for r in R if half[r[0]] == h]; a = np.concatenate([r[2] for r in Q]); b = np.concatenate([r[3][::20] for r in Q]); w = LogisticRegression(C=10).fit(np.vstack([a, b]), np.r_[np.ones(len(a)), np.zeros(len(b))], sample_weight=np.r_[np.full(len(a), len(b) / len(a)), np.ones(len(b))]).coef_[0]; W.append(w); O = [r for r in R if half[r[0]] != h]; t = rate(O, w); res[f"learnt weights, other half {h}"] = dict(weights=dict(zip(PARTS, w.round(3).tolist())), **{str(k): v for k, v in t.to_dict("index").items()}); say(h, w.round(3), t.to_string())
        for nme, w in (("equal", np.ones(4)),) + tuple((p, np.eye(4)[i]) for i, p in enumerate(PARTS)): t = rate(R, w); res[nme] = {str(k): v for k, v in t.to_dict("index").items()}; say(nme, t.to_string())
    old = json.loads(OUT.read_text()) if OUT.exists() else {}; old.update(res); OUT.write_text(json.dumps(old, indent=1))


def fit(d):
    X, cols, kn, s, bg, P = names(d); nm = s.name.to_numpy(); rows = s.row.to_numpy(); look = np.array([bool(OUTLOOK.search(q)) for q in nm]); o = {"cols": np.array(cols), "knots": kn, "part": P}
    for p in PARTS: t = np.ones(len(nm), bool); mu, T, psi = A.learn(X[rows[t]][:, P == p], nm[t], dims=DIMS[p]); o.update({f"{p}_mu": mu, f"{p}_T": T, f"{p}_psi": psi}); say(p, psi.round(2))
    np.savez(MODEL, **o)


if __name__ == "__main__":
    test(sys.argv[2], sys.argv[3]) if sys.argv[1] == "test" else fit(sys.argv[2])
