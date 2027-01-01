"""A check by hand-picked sets a person would call alike, none of them used to teach the model. Given one or three of a set as examples, how high do the others come among homes drawn
at random from the whole country?   Usage: python alike_human.py <dir>"""
import json
import sys

import numpy as np
import pandas as pd

import alike as A
import alike_homes as H
import alike_parts as Q

SETS = {   # street and the start of its postcodes
    "Georgian terraces": [("Royal Crescent", "BA1"), ("The Circus", "BA1"), ("Lansdown Crescent", "BA1"), ("Camden Crescent", "BA1"), ("Great Pulteney Street", "BA2"), ("Royal York Crescent", "BS8"), ("Cornwallis Crescent", "BS8"), ("Regency Square", "BN1"), ("Brunswick Square", "BN3"), ("Lansdown Crescent", "GL50"), ("Canning Street", "L8"), ("Huskisson Street", "L8"), ("Bedford Square", "BN1"), ("Gibson Square", "N1"), ("Myddelton Square", "EC1R"), ("Lloyd Square", "WC1X")],
    "Stone villages": [("High Street", "GL55"), ("High Street", "WR12"), ("The Hill", "OX18"), ("Arlington", "GL7"), ("High Street", "SN14"), ("Church Street", "SN15"), ("The Street", "SN14"), ("Market Place", "SN14"), ("Sheep Street", "GL54"), ("Park Street", "GL54"), ("High Street", "GL54")],
    "Fishing harbours": [("Fore Street", "PL26"), ("Fore Street", "PL13"), ("Lansallos Street", "PL13"), ("Fore Street", "PL29"), ("The Platt", "PL29"), ("Cliff Street", "PL26"), ("The Cliff", "TR19"), ("Fore Street", "TR26"), ("The Wharf", "TR26"), ("King Street", "YO22"), ("The Bolts", "YO22"), ("Church Street", "YO22"), ("Fore Street", "PL23"), ("Passage Street", "PL23")],
    "Garden city and arts and crafts": [("Meadway", "NW11"), ("Hampstead Way", "NW11"), ("Willifield Way", "NW11"), ("Erskine Hill", "NW11"), ("Wilbury Road", "SG6"), ("Norton Way North", "SG6"), ("Handside Lane", "AL8"), ("Brockswood Lane", "AL8"), ("Linden Road", "B30"), ("Bournville Lane", "B30"), ("Parkway", "AL8")],
    "Canal and dockside flats": [("Narrow Street", "E14"), ("Wapping High Street", "E1W"), ("Shad Thames", "SE1"), ("The Quays", "M50"), ("Albert Dock", "L3"), ("Brewery Wharf", "LS10"), ("Redcliff Backs", "BS1"), ("Welsh Back", "BS1")]}


def members(d, seed=1, each=3):
    g = pd.read_parquet(d + "/grain.parquet", columns=["postcode", "uprn", "street", "x", "y"]); rng = np.random.default_rng(seed); o = []; st = g.street.astype(str)
    for k, L in SETS.items():
        for s, p in L:
            r = np.nonzero(((st == s) & g.postcode.str.startswith(p + " ")).to_numpy())[0]
            for i in rng.permutation(r)[:each]: o.append((k, s + " " + p, i))
    return g, pd.DataFrame(o, columns=["set", "street", "row"])


def rate(score, M, Zs, Zr, seed=2, draws=40):
    """score(Z, E) -> likeness. For each set: one and three streets given, the other streets ranked among random homes."""
    out = {}
    for k, t in M.groupby("set"):
        rng = np.random.default_rng(seed); u = t.street.unique(); r = {1: [], 3: []}
        for n in r:
            for _ in range(draws):
                e = rng.choice(u, n, replace=False); i = [rng.choice(np.nonzero((M.street == s).to_numpy())[0]) for s in e]; j = np.nonzero((M.set == k).to_numpy() & ~M.street.isin(e).to_numpy())[0]; b = np.sort(score(Zr, Zs[i])); a = np.searchsorted(b, score(Zs[j], Zs[i])) / len(b); r[n].append([np.median(1 - a), (a > .99).mean()])
        out[k] = {n: [round(float(x), 4) for x in np.mean(v, 0)] for n, v in r.items()}
    return out


def raw(d, M, g):
    """Facts of the picked streets' standing homes, as alike_homes sees them."""
    import scene as S
    u = g.uprn.to_numpy("int64")[M.row.to_numpy()]; want = np.unique(u); c = set(f"{int(a // 10000)}_{int(b // 10000)}" for a, b in zip(g.x.to_numpy()[M.row], g.y.to_numpy()[M.row])); V = np.full((len(want), len(H.SCENE) + len(H.OWN)), np.nan, np.float32)
    for f in c:
        r = H.own(S.NAT / "cells" / f"{f}.parquet", want)
        if r is not None: V[r[0]] = r[2]
    R, _ = H.rest(g.postcode.to_numpy()[M.row.to_numpy()]); return np.hstack([V[np.searchsorted(want, u)], R])


if __name__ == "__main__":
    d = sys.argv[1]; g, M = members(d); print(M.groupby("set").street.agg(["nunique", "size"])); V = raw(d, M, g); ok = np.isfinite(V[:, 0]); M, V = M[ok].reset_index(drop=True), V[ok]; np.save(d + "/human_raw.npy", V); M.to_parquet(d + "/human.parquet"); m = dict(np.load(H.MODEL)); Zs, Zr = H.encode(m, V), np.load(d + "/random_codes.npy")[::4]
    res = {}
    for lab, w in (("all", (1, 1, 1, 1, 1.6)),) + tuple((p, tuple(np.eye(len(Q.PARTS))[i])) for i, p in enumerate(Q.PARTS)):
        res[lab] = rate(lambda Z, E: H.match(m, Z, E, w), M, Zs, Zr)
        for k, r in res[lab].items(): print(lab, "|", k, "| one example: typical place in the top", f"{r[1][0]:.1%}, in the top 1% {r[1][1]:.0%} | three: {r[3][0]:.1%}, {r[3][1]:.0%}", flush=True)
    H.OUT.with_name("ALIKE_HUMAN.json").write_text(json.dumps(res, indent=1))
