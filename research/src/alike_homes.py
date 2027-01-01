"""Likeness home by home: each home's own 360 degree scene and own house facts, with its postcode's facts for the rest, boiled down to 52 small numbers in five parts.

sample <dir>     own facts for one standing home a street name (to learn from) and 200,000 homes at random (the yardstick)     -> <dir>/own_sample.parquet
fit    <dir>     alike_parts.py's model, learnt home by home                                                                -> outputs/national/alike_homes.npz
test   <dir>     the same test on names it has not seen                                                                     -> outputs/signals/ALIKE_HOMES.json
code   <dir> <want.npy> <out>   the 52 numbers for each wanted home (sorted property numbers)                              -> <out>_c.npy, <out>_ok.npy, <out>_row.npy (row in points.parquet)

Usage: PYTHONPATH=research/src python research/src/alike_homes.py <step> ...
"""
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import alike as A
import alike_parts as Q
import scene as S

MODEL = Path("research/outputs/national/alike_homes.npz"); OUT = Path("research/outputs/signals/ALIKE_HOMES.json"); say = A.say
SCENE = [f"scene:s{k}" for k in range(S.UP)] + [f"scene:g{k}" for k in range(S.GA)]; OWN = [c for c in A.GROUPS["house"][1] if c not in ("garden", "sd_u_long", "sd_light_both", "n_houses")]
STEP = 24.                                                # a stored number is 128 + 24 times the real one


def own(f, want):
    """Scene and house facts of the homes in one 10 km square whose property number is wanted."""
    import national_views as N
    h = pq.read_table(f, columns=["uprn", "postcode", "postcode_nearest", "eye_up", "has_garden"] + OWN).to_pandas(); h["postcode"] = h.postcode.where(h.postcode.notna(), h.postcode_nearest); k = h.uprn.to_numpy("int64"); i = np.minimum(np.searchsorted(want, k), len(want) - 1); t = np.nonzero((want[i] == k) & h.eye_up.notna().to_numpy())[0]
    if not len(t): return None
    P = N.load_panos(S.NAT, N._cid(f.stem)); X, Y, face = S.scenes(*(P[q][t] for q in ("pu_a", "pu_c", "pu_w", "pg_a", "pg_c", "pg_w"))); g = h.has_garden.to_numpy(bool)[t]; Z = S.project(dict(np.load(S.MODEL)), X, Y, g); return i[t], h.postcode.to_numpy()[t], np.hstack([Z, h[OWN].iloc[t].to_numpy(np.float32)]), face


def _sample(f):
    r = own(f, WANT); return None if r is None else pd.DataFrame(r[2], columns=SCENE + ["house:" + c for c in OWN]).assign(uprn=WANT[r[0]], postcode=r[1])


def pool(fn, n=2):
    fs = S.cells(); t = time.time()
    with get_context("fork").Pool(n) as p:
        for i, r in enumerate(p.imap_unordered(fn, fs, chunksize=1)):
            if i % 200 == 0: say(i, "of", len(fs), round(time.time() - t), "s")
            if r is not None: yield r


def sample(d):
    global WANT
    g = pd.read_parquet(d + "/grain.parquet", columns=["postcode", "x", "y", "uprn", "street"]); s = A.kinds(g); u = g.uprn.to_numpy("int64"); rng = np.random.default_rng(12); allu = pq.read_table("research/data/ew_positions.parquet", columns=["uprn"]).column(0).to_numpy(); r = rng.choice(allu, 230_000, replace=False).astype("int64"); WANT = np.unique(np.concatenate([u[s.row.to_numpy()], r])); o = pd.concat(pool(_sample)); o["random"] = np.isin(o.uprn, r); o[o.columns[:-3]] = o[o.columns[:-3]].astype("float32"); o.to_parquet(d + "/own_sample.parquet", compression="zstd", index=False); say("homes", len(o), "random", int(o.random.sum()))


def rest(pc):
    """The postcode's facts, for any list of postcodes."""
    X = []; cols = []
    for k, (f, c) in A.GROUPS.items():
        if k in ("scene", "people"): continue
        c = ["garden", "sd_u_long", "sd_light_both", "n_houses"] if k == "house" else c; t = pq.read_table(A.SIG.format(f), columns=None if c is None else ["postcode"] + c).to_pandas().drop_duplicates("postcode").set_index("postcode"); i = t.index.get_indexer(pc); v = t.to_numpy(np.float32)[i]; v[i < 0] = np.nan; X.append(v); cols += [f"{k}:{q}" for q in t.columns]
    return np.hstack(X), cols


def setup(d):
    o = pd.read_parquet(d + "/own_sample.parquet"); R, rc = rest(o.postcode.to_numpy()); oc = [c for c in o.columns if ":" in c]; V = np.hstack([o[oc].to_numpy(np.float32), R]); cols = oc + rc; rnd = o.random.to_numpy(); kn = np.array([np.nanquantile(V[rnd, j], np.linspace(0, 1, A.KNOTS)) for j in range(V.shape[1])], np.float32); X = np.column_stack([A.gauss(V[:, j], kn[j]) for j in range(V.shape[1])]).astype(np.float32); P = np.array([Q.part(c) for c in cols])
    g = pd.read_parquet(d + "/grain.parquet", columns=["postcode", "x", "y", "uprn", "street"]); s = A.kinds(g); at = pd.Series(np.arange(len(o)), index=o.uprn); at = at[~at.index.duplicated()]; s["row"] = at.reindex(g.uprn.to_numpy()[s.row.to_numpy()]).to_numpy(); s = s[s.row.notna()].copy(); s["row"] = s.row.astype(int); b = np.random.default_rng(9).choice(np.nonzero(rnd)[0], 8000, replace=False); xy = pd.Series(np.arange(len(g)), index=g.postcode).reindex(o.postcode.to_numpy()[b]); ok = xy.notna().to_numpy(); b = b[ok]; xy = xy[ok].astype(int).to_numpy(); return X, cols, kn, s.reset_index(drop=True), (b, ((g.x // 100000).astype(int) * 100 + (g.y // 100000).astype(int)).to_numpy()[xy]), P, rnd


def test(d):
    X, cols, kn, s, bg, P, _ = setup(d); R = Q.trial(X, P, s, bg, "every name"); res = {}
    for nme, w in (("equal", np.ones(len(Q.PARTS))),) + tuple((p, np.eye(len(Q.PARTS))[i]) for i, p in enumerate(Q.PARTS)): t = Q.rate(R, w); res[nme] = {str(k): v for k, v in t.to_dict("index").items()}; say(nme, t.to_string())
    OUT.write_text(json.dumps(res, indent=1))


def fit(d):
    X, cols, kn, s, bg, P, rnd = setup(d); nm = s.name.to_numpy(); rows = s.row.to_numpy(); o = {"cols": np.array(cols), "knots": kn, "part": P}
    for p in Q.PARTS:
        mu, T, psi = A.learn(X[rows][:, P == p], nm, dims=Q.DIMS[p]); Z = (X[rnd][:, P == p] - mu) @ T; o.update({f"{p}_mu": mu, f"{p}_T": T, f"{p}_psi": psi, f"{p}_all_mean": Z.mean(0), f"{p}_all_sd": Z.std(0)}); say(p, "psi", psi.round(2), "spread of all homes", Z.std(0).round(2))
    np.savez(MODEL, **o)


def encode(m, V):
    """Raw facts -> the 52 numbers, as stored."""
    o = []
    X = np.column_stack([A.gauss(V[:, j], m["knots"][j]) for j in range(V.shape[1])]).astype(np.float32)
    for p in Q.PARTS: o.append((X[:, m["part"] == p] - m[f"{p}_mu"]) @ m[f"{p}_T"])
    return np.clip(np.round(128 + STEP * np.hstack(o)), 0, 255).astype(np.uint8)


def _code(f):
    r = own(f, WANT)
    if r is None: return None
    i = PCI.get_indexer(r[1]); V = np.hstack([r[2], REST[np.maximum(i, 0)]]); V[i < 0, r[2].shape[1]:] = np.nan; return r[0], encode(M, V), i.astype(np.int32)


def code(d, want, out):
    global WANT, M, REST, PCI
    WANT = np.load(want); M = dict(np.load(MODEL)); g = pd.read_parquet(d + "/points.parquet", columns=["postcode"]); PCI = pd.Index(g.postcode); REST, rc = rest(g.postcode.to_numpy()); assert list(M["cols"][len(SCENE) + len(OWN):]) == rc; O = np.zeros((len(WANT), sum(Q.DIMS.values())), np.uint8); ok = np.zeros(len(WANT), np.uint8); row = np.full(len(WANT), -1, np.int32)
    for i, z, r in pool(_code): O[i] = z; ok[i] = 1; row[i] = r
    np.save(out + "_c.npy", O); np.save(out + "_ok.npy", ok); np.save(out + "_row.npy", row); say("coded", int(ok.sum()), "of", len(WANT))


def places(d, homes, *bands):
    """The user's own named places as raw facts: (names, rows). Those outside the national set take their scene from alike_places.py; their plot and sun facts stay unknown."""
    H = json.load(open(homes)); B = {k: v for f in bands for k, v in np.load(f).items()}; rows = []; pcs = []; nm = []; m = dict(np.load(S.MODEL))
    for h in H:
        if h["key"] + "_ua" in B:
            g = lambda q: B[f"{h['key']}_{q}"][None]; X, Y, face = S.scenes(*(g(q) for q in ("ua", "uc", "uw", "ga", "gc", "gw"))); w = B[h["key"] + "_uw"][0] < 255; v = dict.fromkeys(OWN, np.nan); v.update(u_water=w.mean(), u_tidal=w.mean(), storeys=h["storeys"]); r = np.hstack([S.project(m, X, Y, np.array([True]))[0], [v[c] for c in OWN]])
        else:
            f = S.NAT / "cells" / f"{int(h['x'] // 10000)}_{int(h['y'] // 10000)}.parquet"; c = pq.read_table(f, columns=["x", "y", "uprn", "eye_up"]).to_pandas(); c = c[c.eye_up.notna()]; u = c.uprn.to_numpy("int64")[np.argmin(np.hypot(c.x - h["x"], c.y - h["y"]))]; r = own(f, np.array([u]))[2][0]
        rows.append(r); pcs.append(h["postcode"]); nm.append(h["key"])
    R, _ = rest(np.array(pcs)); return nm, np.hstack([np.array(rows, np.float32), R])


def parts_of(Z):
    i = np.cumsum([0] + list(Q.DIMS.values())); return {p: (Z[:, i[k]:i[k + 1]].astype(np.float32) - 128) / STEP for k, p in enumerate(Q.PARTS)}


def match(m, Z, E, w=(1, 1, 1, 1, 1.6)):
    z, e = parts_of(Z), parts_of(E); return sum(w[k] * A.score(z[p], e[p], m[f"{p}_psi"]) for k, p in enumerate(Q.PARTS))


def yours(d, homes, *bands):
    """Leave one of the user's places out, give the others as examples, and see how high it comes among homes drawn at random from the whole country."""
    m = dict(np.load(MODEL)); nm, V = places(d, homes, *bands); E = encode(m, V); o = pd.read_parquet(d + "/own_sample.parquet"); o = o[o.random]; R, _ = rest(o.postcode.to_numpy()); Z = encode(m, np.hstack([o[[c for c in o.columns if ":" in c]].to_numpy(np.float32), R])); np.save(d + "/random_codes.npy", Z); np.save(d + "/places_codes.npy", E); json.dump(nm, open(d + "/places_names.json", "w")); mine = [nm.index(k) for k in ("fort", "trelissick", "cotehele", "tr36rb") if k in nm]; res = {}
    for w, lab in (((1, 1, 1, 1, 1.6), "all parts"),) + tuple((tuple(np.eye(len(Q.PARTS))[i]), p) for i, p in enumerate(Q.PARTS)):
        for i in mine:
            e = E[[k for k in mine if k != i]]; q = float((match(m, Z, e, w) >= match(m, E[[i]], e, w)[0]).mean()); one = [float((match(m, Z, E[[k]], w) >= match(m, E[[i]], E[[k]], w)[0]).mean()) for k in mine if k != i]; res[f"{lab}: {nm[i]}"] = dict(top_share=round(q, 5), from_one_example=[round(v, 5) for v in one]); say(lab, nm[i], "comes in the top", f"{q:.2%}", "given the other", len(mine) - 1, "; given one of them", [f"{v:.1%}" for v in one])
    old = json.loads(OUT.read_text()) if OUT.exists() else {}; old["yours"] = res; OUT.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    {"sample": sample, "fit": fit, "test": test, "code": code, "yours": yours}[sys.argv[1]](*sys.argv[2:])
