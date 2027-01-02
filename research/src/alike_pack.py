"""Files for the "homes like these" page. Every home in them is one real house whose building we are sure of (alike_sure.py): the homes to find, and the addresses a person can point at as an example.

read <dir> <plans dir> <tmp>   one pass over the national views and the building facts      -> <tmp>/pack.npz (330 MB: put it in /dev/shm)
write <dir> <tmp> <out> <homes.json> <bands ...> <plans dir>   the page's files:
   p/<AREA>.bin     the addresses, by postcode: a JSON header {pc, line: one a postcode; own: one a house}, then planes of bytes. One value a postcode: 17 likeness (setting, climate, age), 5 facts, easting and northing / 10 m
                    (2 bytes each, high first), how many houses. One a house: 17 likeness (view, home, building; halved), water in view, main outlook, metres east and north of the postcode's point + 32768 (2 bytes each),
                    where its drawing is: group (255: not here), row (2 bytes), and whether the views pages hold it
   c/<k>.bin        homes likely to sell, in 120 groups of alike homes: header {own, line, pc: joined by "|"}, planes: 34 likeness, 9 facts, main outlook, easting and northing / 10 m, chance x 1000, type, predicted price (2 bytes), others likely to sell in the postcode
   v/<k><a|b>.bin   the same homes' views in the same order, halved: heights 7 x 120 (bands hidden behind nearer ones left out), what stands there (4 x 120, two to a byte), water 2 x 120
   sample.bin       4,000 houses at random, to measure "closer than" against
   index.json       (also on its own: index <dir> <out> <homes.json> <bands ...> <plans dir>) the model (for the browser to score with), the groups' centres and sizes, the named places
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

import alike_building as AB
import alike_homes as H
import alike_parts as Q
import building as B
import scene as S

KEEP = {"view": 7, "setting": 9, "home": 5, "climate": 4, "age": 4, "building": AB.DIM}; N5 = sum(KEEP[p] for p in Q.PARTS); NK = sum(KEEP.values()); GROUPS = 120; say = H.say
off = np.cumsum([0] + list(Q.DIMS.values())); USE = np.concatenate([np.arange(off[i], off[i] + KEEP[p]) for i, p in enumerate(Q.PARTS)])
RC = ["near:km_sea", "feel:homes_300", "feel:wood250", "feel:built250", "feel:stands_over_500"]


PARTS = list(KEEP); cut = np.cumsum([0] + list(KEEP.values())); SPAN = {p: np.arange(cut[i], cut[i + 1]) for i, p in enumerate(PARTS)}; BYPC = np.concatenate([SPAN[p] for p in ("setting", "climate", "age")]); BYHOME = np.concatenate([SPAN[p] for p in ("view", "home", "building")])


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


def read(d, plans, tmp):
    global WANT, M, REST, PCI, COLS
    WANT = np.unique(pd.read_parquet(d + "/sure/address.parquet", columns=["uprn"]).uprn.to_numpy("int64")); g = pd.read_parquet(d + "/points.parquet", columns=["postcode"]); M = dict(np.load(H.MODEL)); PCI = pd.Index(g.postcode); REST, rc = H.rest(g.postcode.to_numpy()); COLS = [str(c) for c in M["cols"]]; assert COLS[-len(rc):] == rc; n = len(WANT); Z = np.zeros((n, NK), np.uint8); F = np.full((n, 9), 255, np.uint8); face = np.zeros(n, np.uint8); ok = np.zeros(n, bool); xy = np.zeros((n, 2), np.float32); say("wanted", n)
    for i, z, f, b, p in H.pool(_read, 3): Z[i, :N5] = z; F[i] = f; face[i] = np.round(np.asarray(b, float) % 360 / 2) % 180; xy[i] = p; ok[i] = True
    say("read", int(ok.sum()), "of", n); np.savez(tmp + "/pack.npz", want=WANT, Z=Z, F=F, face=face, ok=ok, xy=xy)
    own = len(COLS) - len(rc); V = np.full((len(g), len(COLS)), np.nan, np.float32); V[:, own:] = REST; z = np.clip(H.encode(M, V)[:, USE] // 4, 0, 63); np.savez(tmp + "/byplace.npz", postcode=g.postcode.to_numpy(str), Z=z[:, BYPC], F=facts(V, COLS)[:, 2:7]); del V, REST; say("postcodes")
    b = B.facts(WANT, 3); say("building facts", b.notna().mean().round(2).to_dict()); Z[:, SPAN["building"]] = np.clip(AB.encode(b.reset_index(drop=True), plans) // 4, 0, 63); np.savez(tmp + "/pack.npz", want=WANT, Z=Z, F=F, face=face, ok=ok, xy=xy); say("done")


def planes(*L): return b"".join(np.ascontiguousarray(x.T).tobytes() for x in L)
def two(v): v = np.clip(np.round(v), 0, 65535).astype(np.uint16); return np.column_stack([v >> 8, v & 255]).astype(np.uint8)


NAMED = (("fort", "Fort House, St Mawes", "its own view, from the national survey"), ("trelissick", "Trelissick House", "its own view, from the 1 metre survey"), ("cotehele", "Cotehele", "its own view, from the 1 metre survey"), ("tr36rb", "A house in Restronguet", "TR3 6RB, its own view"))


def nice(own):
    """House numbers in order, then names."""
    n = own.str.extract(r"^(\d+)")[0].astype(float).fillna(1e6); return n


def write(d, tmp, out, homes, *bands):
    global CW
    from sklearn.cluster import MiniBatchKMeans
    out = Path(out); [(out / q).mkdir(parents=True, exist_ok=True) for q in "pcv"]; P = np.load(tmp + "/pack.npz"); want, Z, F, face, ok, xy = (P[k] for k in ("want", "Z", "F", "face", "ok", "xy")); m = dict(np.load(H.MODEL)); psi = np.concatenate([m[p + "_psi"][:KEEP[p]] for p in Q.PARTS] + [np.load(AB.MODEL)["psi"]]); assert len(psi) == NK
    put = lambda p, b: (out / p).write_bytes(gzip.compress(b, 9)) and (out / p).stat().st_size
    c = pd.read_parquet(d + "/sure/cand.parquet"); i = np.searchsorted(want, c.uprn.to_numpy("int64")); assert (want[i] == c.uprn.to_numpy()).all(); CW = c.uprn.to_numpy("int64"); V = np.zeros((len(CW), 11, 120), np.uint8); keep = np.zeros(len(CW), bool)
    for a, b in H.pool(_views, 3): V[a] = b; keep[a] = ok[i[a]]
    W = ((Z[i] * 4. + 2).astype(np.float32) - 128) / H.STEP * np.sqrt(psi).astype(np.float32); j = np.nonzero(keep)[0]; km = MiniBatchKMeans(GROUPS, batch_size=8192, n_init=3, random_state=1).fit(W[j]); lab = km.predict(W[j]); say("homes", len(j), "group sizes", np.percentile(np.bincount(lab), [0, 10, 50, 90, 100])); s = v = 0; size = []; ctr = []; grp = np.full(len(want), 255, np.uint8); row = np.zeros(len(want), np.uint16)
    for q in range(GROUPS):
        t = j[lab == q]; sub = MiniBatchKMeans(2, n_init=3, random_state=1).fit_predict(W[t]) if len(t) > 50 else np.zeros(len(t), int); t = t[np.argsort(sub, kind="stable")]; h = int((sub == 0).sum()); k = i[t]; r = c.iloc[t]; grp[k] = q; row[k] = np.arange(len(k)); assert len(k) < 65535; size.append([len(t), h]); ctr.append(np.round(W[t].mean(0), 3).tolist())
        head = {"own": "|".join(r.own), "line": "|".join(r.line), "pc": "|".join(r.postcode)}; s += put(f"c/{q}.bin", json.dumps(head, ensure_ascii=False).encode() + b"\n" + planes(Z[k], F[k], face[k][:, None], two(xy[k, 0] / 10), two(xy[k, 1] / 10), np.clip(np.round(r.p_year.to_numpy() * 1000), 0, 255).astype(np.uint8)[:, None], np.array(["DSTF".index(x) for x in r.ptype], np.uint8)[:, None], two(r.value.to_numpy() / 1000), np.clip(r.n.to_numpy() - 1, 0, 255).astype(np.uint8)[:, None]))
        for nme, u in (("a", t[:h]), ("b", t[h:])): v += put(f"v/{q}{nme}.bin", np.ascontiguousarray(V[np.sort(u)][np.argsort(np.argsort(u))]).tobytes())
        if q % 20 == 0: say("group", q, len(t), round(s / 1e6, 1), round(v / 1e6, 1), "MB")
    del V, W; say("homes files", round(s / 1e6, 1), "views", round(v / 1e6, 1), "MB")
    g = pd.read_parquet(d + "/sure/address.parquet", columns=["uprn", "postcode", "own", "line"]); i = np.searchsorted(want, g.uprn.to_numpy("int64")); g = g.assign(i=i)[ok[i]]; B5 = np.load(tmp + "/byplace.npz"); pi = pd.Index(B5["postcode"]); PZ, PF = B5["Z"], B5["F"]; g["q"] = pi.get_indexer(g.postcode); g = g[g.q >= 0]; seen = np.load(d + "/view_pick.npz")["uprn"]; held = np.isin(want, seen); g["area"] = g.postcode.str.extract(r"^([A-Z]+)")[0]; g["num"] = nice(g.own)
    g = g.sort_values(["postcode", "line", "num", "own"], kind="stable"); tot = 0; say("addresses", len(g), "postcodes", g.postcode.nunique()); g["own"] = g.own.str.replace("[|~]", " ", regex=True)
    for a, t in g.groupby("area"):
        pc, st, cnt = np.unique(t.postcode.to_numpy(str), return_index=True, return_counts=True); assert cnt.max() < 256; k = t.i.to_numpy(); w = np.repeat(np.arange(len(pc)), cnt); ln = t.line.to_numpy(str); first = ln[st]; own = np.where(ln == first[w], t.own.to_numpy(str), np.char.add(np.char.add(t.own.to_numpy(str), "~"), ln)); ds = []; last = None
        for q in pc: o, e = q.split(" "); ds.append(e if o == last else q); last = o
        ex, ny = (np.floor(np.add.reduceat(xy[k, z].astype(float), st) / cnt / 10) for z in (0, 1)); dx, dy = np.round(xy[k, 0] - ex[w] * 10) + 32768, np.round(xy[k, 1] - ny[w] * 10) + 32768; qi = t.q.to_numpy()[st]
        tot += put(f"p/{a}.bin", json.dumps({"pc": "|".join(ds), "line": "|".join(first), "own": "|".join(own)}, ensure_ascii=False).encode() + b"\n" + planes(PZ[qi], PF[qi], two(ex), two(ny), cnt.astype(np.uint8)[:, None], Z[k][:, BYHOME] >> 1, F[k, :1], face[k][:, None], two(dx), two(dy), grp[k][:, None], two(row[k]), held[k].astype(np.uint8)[:, None]))
    say("address files", round(tot / 1e6, 1), "MB")
    rng = np.random.default_rng(4); k = np.sort(rng.choice(np.nonzero(ok)[0], 4000, replace=False)); put("sample.bin", json.dumps({"n": len(k)}).encode() + b"\n" + planes(Z[k], F[k], face[k][:, None], two(xy[k, 0] / 10), two(xy[k, 1] / 10)))
    nm, R = H.places(d, homes, *bands); E = np.clip(H.encode(m, R)[:, USE] // 4, 0, 63); FF = facts(R, [str(q) for q in m["cols"]]); J = {h["key"]: h for h in json.load(open(homes))}; T = json.load(open(d + "/web/try.json")); pl = {}
    for key, name, note in NAMED: q = nm.index(key); h = J[key]; pl[key] = {"name": name, "note": note, "z": E[q].tolist() + itself(h, key, d).tolist(), "f": FF[q].tolist(), "face": h["look"], "e": round(h["x"] / 10), "n": round(h["y"] / 10), "view": T[key]}
    json.dump({"parts": KEEP, "psi": [round(float(x), 4) for x in psi], "step": H.STEP, "size": size, "centre": ctr, "homes": int(len(j)), "addresses": int(len(g)), "postcodes": int(g.postcode.nunique()), "area": sorted(g.area.unique()), "places": pl}, open(out / "index.json", "w"), separators=(",", ":"))

def index(d, out, homes, *bands):
    """index.json from the files already written: each group's size and centre, the counts, and the places in NAMED, all of which homes.json must hold."""
    out = Path(out); m = dict(np.load(H.MODEL)); psi = np.concatenate([m[p + "_psi"][:KEEP[p]] for p in Q.PARTS] + [np.load(AB.MODEL)["psi"]]); size = []; ctr = []; un = lambda f: gzip.decompress(f.read_bytes())
    for q in range(GROUPS):
        b = un(out / f"c/{q}.bin"); e = b.index(b"\n") + 1; n = json.loads(b[:e])["pc"].count("|") + 1; z = np.frombuffer(b, np.uint8, NK * n, e).reshape(NK, n); h = len(un(out / f"v/{q}a.bin")); assert h % (11 * 120) == 0
        size.append([n, h // (11 * 120)]); ctr.append(np.round(((z * 4. + 2 - 128) / H.STEP * np.sqrt(psi)[:, None]).mean(1), 3).tolist())
    n_home, n_pc, area = 0, 0, []
    for f in sorted((out / "p").glob("*.bin")): h = json.loads(un(f).split(b"\n", 1)[0]); area.append(f.stem); n_home += h["own"].count("|") + 1; n_pc += h["pc"].count("|") + 1
    nm, R = H.places(d, homes, *bands); E = np.clip(H.encode(m, R)[:, USE] // 4, 0, 63); FF = facts(R, [str(q) for q in m["cols"]]); J = {h["key"]: h for h in json.load(open(homes))}; T = json.load(open(d + "/web/try.json")); pl = {}
    for key, name, note in NAMED: q = nm.index(key); h = J[key]; pl[key] = {"name": name, "note": note, "z": E[q].tolist() + itself(h, key, d).tolist(), "f": FF[q].tolist(), "face": h["look"], "e": round(h["x"] / 10), "n": round(h["y"] / 10), "view": T[key]}
    json.dump({"parts": KEEP, "psi": [round(float(x), 4) for x in psi], "step": H.STEP, "size": size, "centre": ctr, "homes": sum(a for a, _ in size), "addresses": n_home, "postcodes": n_pc, "area": area, "places": pl}, open(out / "index.json", "w"), separators=(",", ":")); say("index", sum(a for a, _ in size), "homes", n_home, "addresses", n_pc, "postcodes")


def itself(h, key, d):
    """A named place's own building, where the national set holds it."""
    f = S.NAT / "cells" / f"{int(h['x'] // 10000)}_{int(h['y'] // 10000)}.parquet"; c = pq.read_table(f, columns=["x", "y", "uprn"]).to_pandas(); u = np.array([c.uprn.to_numpy("int64")[np.argmin(np.hypot(c.x - h["x"], c.y - h["y"]))]]); B.CELLS = [f]; b = B.facts(u, 1).reset_index(drop=True)
    if key in ("trelissick", "cotehele"): b[:] = np.nan                       # great houses: the nearest property number there is a visitor building or a flat
    return np.clip(AB.encode(b, PLANS)[0] // 4, 0, 63)


if __name__ == "__main__": PLANS = sys.argv[3] if sys.argv[1] == "read" else sys.argv.pop(); {"read": read, "write": write, "index": index}[sys.argv[1]](*sys.argv[2:])
