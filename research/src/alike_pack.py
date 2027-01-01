"""Files for the "homes like these" page: every postcode as a possible example, and every home alike_pick.py chose, each with its likeness numbers, nine plain facts and, for the homes, its drawable view.

read <dir>          one pass over the national views        -> <dir>/pack.npz
write <dir> <out>   the page's files:
   p/<AREA>.bin     postcodes as examples: a JSON header line {pc:[...]}, then planes of bytes, one value a postcode: 29 likeness, 9 facts, main outlook, easting and northing / 10 m (2 bytes each, high first), then where its drawing is: group, row (2 bytes), then the last metre of easting x 16 and of northing
   c/<k>.bin        homes, in 120 groups of alike homes: header {own, line, pc: joined by "|"}, then the same planes, then chance x 1000, type, predicted price (2 bytes), others likely to sell in the postcode
   v/<k><a|b>.bin   the same homes' views in the same order, halved: heights 7 x 120 (bands hidden behind nearer ones left out), what stands there (4 x 120, two to a byte), water 2 x 120
   sample.bin       4,000 homes at random, as in p/, to measure "closer than" against
   index.json       the model (for the browser to score with), the groups' centres and sizes, the named places
Holds addresses and home-level scores: for a private page only, never the repo.
"""
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import alike_homes as H
import alike_parts as Q
import scene as S

KEEP = {"view": 7, "setting": 9, "home": 5, "climate": 4, "age": 4}; NK = sum(KEEP.values()); GROUPS = 120; say = H.say
off = np.cumsum([0] + list(Q.DIMS.values())); USE = np.concatenate([np.arange(off[i], off[i] + KEEP[p]) for i, p in enumerate(Q.PARTS)])
RC = ["near:km_sea", "feel:homes_300", "feel:wood250", "feel:built250", "feel:stands_over_500"]


def facts(V, cols):
    c = {k: V[:, cols.index(k)] for k in RC + ["house:u_water", "house:u_longest_km", "house:storeys", "house:sun_equinox"]}; f = np.column_stack([c["house:u_water"] * 180, c["house:u_longest_km"] * 8, np.sqrt(c["feel:homes_300"]) * 3, c["feel:wood250"] * 200, c["feel:built250"] * 200, 128 + c["feel:stands_over_500"], np.sqrt(c["near:km_sea"]) * 26, c["house:storeys"], c["house:sun_equinox"] * 20]); return np.where(np.isfinite(f), np.clip(np.round(f), 0, 254), 255).astype(np.uint8)   # 255: not known


def _read(f):
    r = H.own(f, WANT)
    if r is None: return None
    i = PCI.get_indexer(r[1]); V = np.hstack([r[2], REST[np.maximum(i, 0)]]); V[i < 0, r[2].shape[1]:] = np.nan; Z = np.clip(H.encode(M, V)[:, USE] // 4, 0, 63); h = pq.read_table(f, columns=["uprn", "x", "y"]).to_pandas(); k = h.uprn.to_numpy("int64"); u = pd.Series(np.arange(len(k)), index=k); u = u[~u.index.duplicated()].reindex(WANT[r[0]]).to_numpy()
    return r[0], Z, facts(V, COLS), (r[3] if r[3].ndim == 1 else r[3][:, 0]), np.column_stack([h.x.to_numpy()[u], h.y.to_numpy()[u]]).astype(np.float32)


def _views(f):
    """The chosen homes' views in one 10 km square, ready to store."""
    import national_views as N
    h = pq.read_table(f, columns=["uprn", "eye_up"]).to_pandas(); k = h.uprn.to_numpy("int64"); j = np.minimum(np.searchsorted(CW, k), len(CW) - 1); t = np.nonzero((CW[j] == k) & h.eye_up.notna().to_numpy())[0]
    if not len(t): return None
    P = N.load_panos(S.NAT, N._cid(f.stem)); return j[t], tight(*(P["pu_" + q][t] for q in "acw"))


def tight(a, c, w):
    m = np.maximum.accumulate(a, axis=1); a = a.copy(); a[:, 1:][a[:, 1:] <= m[:, :-1]] = 0; c = np.where(a[:, :4] == 0, 0, c).astype(np.uint8); return np.concatenate([a, c[:, [0, 2]] | (c[:, [1, 3]] << 4), w], 1)


def read(d):
    global WANT, CW, M, REST, PCI, COLS
    CW = np.load(d + "/cand_want.npy"); g = pd.read_parquet(d + "/points.parquet"); WANT = np.unique(np.concatenate([CW, g.uprn.to_numpy("int64")])); M = dict(np.load(H.MODEL)); PCI = pd.Index(g.postcode); REST, rc = H.rest(g.postcode.to_numpy()); COLS = [str(c) for c in M["cols"]]; assert COLS[-len(rc):] == rc; n = len(WANT); Z = np.zeros((n, NK), np.uint8); F = np.full((n, 9), 255, np.uint8); face = np.zeros(n, np.uint8); ok = np.zeros(n, bool); xy = np.zeros((n, 2), np.float32); say("wanted", n)
    for i, z, f, b, p in H.pool(_read): Z[i] = z; F[i] = f; face[i] = np.round(np.asarray(b, float) % 360 / 2) % 180; xy[i] = p; ok[i] = True
    np.savez_compressed(d + "/pack.npz", want=WANT, Z=Z, F=F, face=face, ok=ok, xy=xy); say("read", int(ok.sum()), "of", n)


def planes(*L): return b"".join(np.ascontiguousarray(x.T).tobytes() for x in L)
def two(v): v = np.clip(np.round(v), 0, 65535).astype(np.uint16); return np.column_stack([v >> 8, v & 255]).astype(np.uint8)


NAMED = (("fort", "Fort House, St Mawes", "its own view, from the national survey"), ("trelissick", "Trelissick House", "its own view, from the 1 metre survey"), ("cotehele", "Cotehele", "its own view, from the 1 metre survey"), ("tr36rb", "A house in Restronguet", "TR3 6RB, its own view"))


def i_all(rng, want, ok, n=4000):
    """Homes drawn at random from every postcode's standing home: what "closer than so many homes" is measured against."""
    return np.sort(rng.choice(np.nonzero(ok)[0], n, replace=False))


def write(d, out, homes, *bands):
    global CW
    from sklearn.cluster import MiniBatchKMeans
    out = Path(out); [(out / q).mkdir(parents=True, exist_ok=True) for q in "pcv"]; P = np.load(d + "/pack.npz"); want, Z, F, face, ok, xy = (P[k] for k in ("want", "Z", "F", "face", "ok", "xy")); m = dict(np.load(H.MODEL)); psi = np.concatenate([m[p + "_psi"][:KEEP[p]] for p in Q.PARTS]); tot = 0
    put = lambda p, b: (out / p).write_bytes(gzip.compress(b, 9)) and (out / p).stat().st_size
    c = pd.read_parquet(d + "/cand.parquet"); i = np.searchsorted(want, c.uprn.to_numpy()); CW = c.uprn.to_numpy("int64"); V = np.zeros((len(CW), 11, 120), np.uint8); keep = ok[i].copy(); keep[:] = False
    for a, b in H.pool(_views): V[a] = b; keep[a] = ok[i[a]]                     # 727 MB, held in memory: written straight into the packed files
    W = ((Z * 4 + 2).astype(np.float32) - 128) / H.STEP * np.sqrt(psi); X = W[i]; j = np.nonzero(keep)[0]; km = MiniBatchKMeans(GROUPS, batch_size=8192, n_init=3, random_state=1).fit(X[j]); lab = km.predict(X[j]); say("homes", len(j), "group sizes", np.percentile(np.bincount(lab), [0, 10, 50, 90, 100])); s = v = 0; WHERE = {}; size = []; ctr = []; spread = []
    for q in range(GROUPS):
        t = j[lab == q]; sub = MiniBatchKMeans(2, n_init=3, random_state=1).fit_predict(X[t]) if len(t) > 50 else np.zeros(len(t), int); t = t[np.argsort(sub, kind="stable")]; h = int((sub == 0).sum()); k = i[t]; r = c.iloc[t]; WHERE.update({x: (q, y) for y, x in enumerate(r.postcode)}); size.append([len(t), h]); ctr.append(np.round(X[t].mean(0), 3).tolist())
        head = {"own": "|".join(r.own), "line": "|".join(r.line), "pc": "|".join(r.postcode)}; s += put(f"c/{q}.bin", json.dumps(head, ensure_ascii=False).encode() + b"\n" + planes(Z[k], F[k], face[k][:, None], two(xy[k, 0] / 10), two(xy[k, 1] / 10), np.clip(np.round(r.p_year.to_numpy() * 1000), 0, 255).astype(np.uint8)[:, None], np.array(["DSTF".index(x) for x in r.ptype], np.uint8)[:, None], two(r.value.to_numpy() / 1000), np.clip(r.n.to_numpy() - 1, 0, 255).astype(np.uint8)[:, None]))
        for nme, u in (("a", t[:h]), ("b", t[h:])): v += put(f"v/{q}{nme}.bin", np.ascontiguousarray(V[np.sort(u)][np.argsort(np.argsort(u))]).tobytes())
        if q % 20 == 0: say("group", q, len(t), round(s / 1e6, 1), round(v / 1e6, 1), "MB")
    hs = s
    g = pd.read_parquet(d + "/points.parquet"); i = np.searchsorted(want, g.uprn.to_numpy("int64")); g = g[ok[i]]; i = i[ok[i]]; g = g.assign(i=i, area=g.postcode.str.extract(r"^([A-Z]+)")[0]).sort_values("postcode"); say("postcodes", len(g), "with a drawing here", sum(q in WHERE for q in g.postcode)); s = 0
    for a, t in g.groupby("area"):
        k = t.i.to_numpy(); pc = t.postcode.str.split(" ", expand=True); ds = []; last = None
        for o, q in zip(pc[0], pc[1]): ds.append(q if o == last else o + " " + q); last = o
        s += put(f"p/{a}.bin", json.dumps({"pc": "|".join(ds)}).encode() + b"\n" + planes(Z[k], F[k], face[k][:, None], two(np.floor(xy[k, 0] / 10)), two(np.floor(xy[k, 1] / 10)), np.array([WHERE.get(q, (255, 0))[0] for q in t.postcode], np.uint8)[:, None], two(np.array([WHERE.get(q, (255, 0))[1] for q in t.postcode])), (np.floor(xy[k, 0]) % 10 * 16 + np.floor(xy[k, 1]) % 10).astype(np.uint8)[:, None]))
    say("postcode files", s / 1e6, "MB")
    rng = np.random.default_rng(4); k = i_all(rng, want, ok); put("sample.bin", json.dumps({"n": len(k)}).encode() + b"\n" + planes(Z[k], F[k], face[k][:, None], two(xy[k, 0] / 10), two(xy[k, 1] / 10)))
    nm, R = H.places(d, homes, *bands); E = np.clip(H.encode(m, R)[:, USE] // 4, 0, 63); FF = facts(R, [str(q) for q in m["cols"]]); J = {h["key"]: h for h in json.load(open(homes))}; T = json.load(open(d + "/web/try.json")); pl = {}
    for key, name, note in NAMED: q = nm.index(key); h = J[key]; pl[key] = {"name": name, "note": note, "z": E[q].tolist(), "f": FF[q].tolist(), "face": h["look"], "e": round(h["x"] / 10), "n": round(h["y"] / 10), "view": T[key]}
    json.dump({"parts": KEEP, "psi": [round(float(x), 4) for x in psi], "step": H.STEP, "size": size, "centre": ctr, "homes": int(len(j)), "postcodes": int(len(g)), "area": sorted(g.area.unique()), "places": pl}, open(out / "index.json", "w"), separators=(",", ":")); say("homes files", round(hs / 1e6, 1), "views", round(v / 1e6, 1), "MB")


if __name__ == "__main__": {"read": read, "write": write}[sys.argv[1]](*sys.argv[2:])
