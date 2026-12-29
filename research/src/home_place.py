"""Which property each home is, from the numbering of the street around it.

The sale records name a home by its address, the maps, certificates and plot outlines by its property number (UPRN). Most
homes had no way across: their last sale left no certificate, and no register of addresses is open. But councils numbered
their properties street by street, so along one street in one postcode the property number rises with the house number
four times in five, often by exactly one a house. So a home's neighbours say where it must fall. For every home and every
property in its postcode this weighs:

  - the neighbours, under four patterns of numbering (up or down, by one a house or one a pair): does a property stand
    where the pattern puts them, is it of their kind, is it the one their certificate or the Land Registry gave them;
  - the home's own certificate match (match_asof.py), its kind, and whether its price fits the floor area;
  - whether another home has a better claim: no property is given to two homes.

It learns from the homes the Land Registry has itself named (official_uprn.py), on the evidence as it stood before their
latest sale, because that is how a home that has not sold lately looks to us. Tested on postcode sectors it has not seen.

The addresses are Price Paid Data's, licensed for personal, non-commercial use and for showing price information. Any
other use needs Royal Mail's permission first. Everything written here stays in folders git ignores, except the report.

Writes research/outputs/site5_cache/home_place.parquet, one row an address: key, uprn and p (the likeliest property and
its chance), plot and plot_hi (log m2: the even-chance size, and the size one in five would be above), area (log floor
area), known_plot and known_area (the share of the chance on properties whose size is known), kind (0 numbered house,
1 named house, 2 flat); and research/outputs/lab/home_place.json, the test, with the cut-off for each kind.
home_uprn.py puts homes on their property from it, and home_size.py takes the sizes.

    python research/src/home_place.py build     addresses in street order, properties in number order      (5 minutes)
    python research/src/home_place.py test      tests on a tenth of the country, then fits the model       (6 minutes)
    python research/src/home_place.py large     the same test for big plots, on the whole country          (3 minutes)
    python research/src/home_place.py place     every address                                             (30 minutes)

refresh.sh runs build and place when there are new sales; test and large are by hand, about once a year.
Usage: PYTHONPATH=research/src, after home_address.py, price_model.py owners and plot_area.py.
"""
import glob
import json
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import lightgbm as lgb
import numba as nb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

CACHE = Path("research/outputs/site5_cache")
WORK = CACHE / "place"
MODEL, REPORT = Path("research/outputs/lab/home_place.txt"), Path("research/outputs/lab/home_place.json")
RIGHT = .90                                                                        # a home counts as placed where answers this sure are right nine times in ten
T_TEST = 360                                                                       # January 2025, in months from January 1995: the evidence the model learns from
NEAR, WIDE = 8, 40                                                                 # how many house numbers away a neighbour may be
MOST = 400                                                                         # postcodes with more properties than this are left out
PAR = dict(objective="binary", learning_rate=.12, num_leaves=63, min_data_in_leaf=200, verbose=-1, num_threads=4, feature_fraction=.7, max_bin=127)
ROUNDS = 120
KNOWN = .5                                                                         # a size is drawn from the likely properties where at least this share of the chance falls on ones whose size we know
NB = 4 * 2 * 3 + 14
NAMES = [f"{e}_{s}_{w}" for s in ("up1", "up2", "dn1", "dn2") for w in ("near", "wide") for e in ("exist", "cert", "off")] + [
    "cert", "kind", "off_gap", "off_gap_step", "mono_off", "mono_cert", "claimed", "rank_u", "rank_a", "n_u", "n_a", "n_anch", "block", "near_named",
    "area", "plot", "plot_homes", "area_rel", "plot_rel", "price", "type", "named", "flat", "first", "new", "price_m2", "num", "since"]
T0 = time.time()


def say(*a):
    print(f"{time.time() - T0:4.0f} s", *a, flush=True)


def month(y, m):
    return (y - 1995) * 12 + m - 1


# ---------------------------------------------------------------------------------------------------- the addresses
NUM = re.compile(r"^(\d+)\s*([A-Za-z]?)\b")


def parse(own):
    """'Flat 3, 12a' or '12a' or 'Rose Cottage' as house number, letter, flat number (-1 none) and place in the alphabet."""
    a = own.rsplit(", ", 1); b = a[-1]; f = a[0] if len(a) == 2 else ""; m = NUM.match(b)
    num = int(m[1]) if m and len(m[1]) <= 5 else -1; suf = ord(m[2].upper()) - 64 if m and m[2] else 0; flat = -1
    if f:
        g = re.search(r"(\d+)", f); flat = int(g[1]) if g and len(g[1]) <= 5 else (ord(f.strip()[-1].upper()) - 64 if re.search(r"\b[A-Za-z]$", f) else 0)
    v = 0
    for c in re.sub(r"[^A-Z]", "", re.sub(r"^THE ", "", b.upper()))[:6].ljust(6, "@") if num < 0 else "":
        v = v * 27 + (ord(c) - 64)
    return num, suf, flat, v if num < 0 else -1


def one_year(f):
    d = pd.read_parquet(f); own, line = ([str(c) for c in d[k].cat.categories] for k in ("own", "line")); q = np.array([parse(c) for c in own], dtype="int64").reshape(-1, 4)[d.own.cat.codes]
    h = lambda v, code: pd.util.hash_array(np.array(v, dtype=object)).astype("int64")[code]                                                         # noqa: E731
    return pd.DataFrame({"key": d.key.to_numpy(), "num": q[:, 0].astype("int32"), "suf": q[:, 1].astype("int8"), "flat": q[:, 2].astype("int32"), "name": q[:, 3].astype("int32"),
                         "street": h([c.split(",")[0].strip().upper() for c in line], d.line.cat.codes), "bld": h([c.rsplit(", ", 1)[-1].upper() for c in own], d.own.cat.codes)})


def build():
    WORK.mkdir(exist_ok=True)
    with Pool(4) as p:                                                             # the latest form of each address
        R = pd.concat(p.map(one_year, sorted(glob.glob("research/data/live/addresses/pp-*.parquet"), reverse=True), chunksize=1), ignore_index=True).drop_duplicates("key", keep="first")
    t = pq.read_table("research/data/live/transactions.parquet", columns=["key", "year", "month", "price", "ptype", "is_new", "postcode"]).to_pandas(); t["postcode"] = t.postcode.astype("category"); pcs = pd.Index(t.postcode.cat.categories.astype(str))
    med = np.log(t.price.clip(lower=1)).groupby(t.year).median(); t = pd.DataFrame({"key": t.key, "m": month(t.year.astype("int32"), t.month.astype("int32")), "adj": (np.log(t.price.clip(lower=1)) - med.reindex(t.year).to_numpy()).astype("float32"),
        "pt": t.ptype.astype(str).map({"D": 0, "S": 1, "T": 2, "F": 3}).fillna(-1).astype("int8"), "new": t.is_new, "pc": t.postcode.cat.codes.astype("int32")}).sort_values(["key", "m"], kind="stable")
    first = t.drop_duplicates("key")[["key", "m", "new"]].rename(columns={"m": "m0", "new": "new0"}); last = t.drop_duplicates("key", keep="last")[["key", "m", "adj", "pt", "pc"]]; before = t[t.m < T_TEST].drop_duplicates("key", keep="last")[["key", "m", "adj"]].rename(columns={"m": "m_then", "adj": "adj_then"}); del t
    R = R.merge(last, on="key").merge(first, on="key").merge(before, on="key", how="left"); say(f"{len(R):,} addresses; numbered {(R.num >= 0).mean():.1%}, flats {(R.flat >= 0).mean():.1%}")

    # in street order: by street within a postcode sector, or by building for flats, then by number
    flat = R.flat.to_numpy() >= 0; num = np.where(flat, R.flat, R.num).astype("int32"); num = np.where(num > 40000, -1, num); sec = pd.factorize(pcs.str[:-2])[0].astype("int64"); pc = R.pc.to_numpy("int32")
    g = pd.factorize(np.where(flat, pd.util.hash_array((R.bld.to_numpy() * 31 + pc).astype("int64")).astype("int64"), pd.util.hash_array((R.street.to_numpy() * 31 + sec[pc]).astype("int64")).astype("int64")))[0].astype("int64")
    o = np.lexsort((R.suf.to_numpy(), num, g)); R = R.iloc[o].reset_index(drop=True); g, num, flat, pc = g[o], num[o], flat[o], pc[o]; st = np.flatnonzero(np.r_[True, g[1:] != g[:-1]]); en = np.r_[st[1:], len(g)]; key = R.key.to_numpy()
    z = dict(key=key, num=num, name=np.where(flat, -1, R.name.to_numpy()).astype("int32"), flat=flat, pc=pc, pt=R.pt.to_numpy("int8"), adj=R.adj.to_numpy("float32"), m=R.m.to_numpy("int32"), m0=R.m0.to_numpy("int32"), new0=R.new0.to_numpy(bool), adj_then=R.adj_then.to_numpy("float32"),
             m_then=R.m_then.fillna(-1).to_numpy("int32"), lo=np.repeat(st, en - st).astype("int32"), hi=np.repeat(en, en - st).astype("int32"), sec=sec, off=pd.read_parquet("research/data/uprn/official.parquet").set_index("key").uprn.reindex(key).fillna(-1).to_numpy("int64")); del R
    po = np.argsort(pc, kind="stable").astype("int32"); n = len(pcs); z.update(po=po, pclo=np.searchsorted(pc[po], np.arange(n)), pchi=np.searchsorted(pc[po], np.arange(n), "right"))

    # every property in those postcodes, in number order, with its plot
    t = pq.read_table("research/data/onsud/uprn_postcode.parquet"); u = t["uprn"].to_numpy(); c = t["postcode"].combine_chunks(); c = c if pa.types.is_dictionary(c.type) else c.dictionary_encode(); up = pcs.get_indexer(c.dictionary.to_pylist())[c.indices.to_numpy(zero_copy_only=False)].astype("int32"); del t, c
    k = up >= 0; u, up = u[k].astype("int64"), up[k]; o = np.lexsort((u, up)); u, up = u[o], up[o]; z.update(ulo=np.searchsorted(up, np.arange(n)), uhi=np.searchsorted(up, np.arange(n), "right"))
    p = pd.concat([pd.read_parquet(f, columns=["uprn", "m2", "n"]) for f in glob.glob("research/data/plots/*.parquet")], ignore_index=True).sort_values("m2").drop_duplicates("uprn"); o = np.argsort(u).astype("int32")
    np.savez(WORK / "properties.npz", u=u, order=o, plot=put(u, o, p.uprn, np.log(np.maximum(p.m2.to_numpy(), 1)), np.nan, "float32"), pn=put(u, o, p.uprn, np.minimum(p.n.to_numpy(), 30000), 0, "int16"))
    np.savez(WORK / "addresses.npz", **z); say(f"{len(u):,} properties; official answers for {(z['off'] >= 0).sum():,}")


def put(u, order, x, v, empty, kind):
    """Values given by property number, on the properties' own rows."""
    s = u[order]; x, v = np.asarray(x), np.asarray(v); i = np.minimum(np.searchsorted(s, x), len(s) - 1); h = s[i] == x; r = np.full(len(u), empty, kind); r[order[i[h]]] = v[h]; return r


def certificates(z, u, before=None):
    """What the certificates said by a given month: each property's kind and floor area, and each home's three likeliest matches."""
    w = None if before is None else [("m", "<", before)]
    f = pq.read_table(CACHE / "floor.parquet", columns=["uprn", "m", "area", "kind"], filters=w).to_pandas().drop_duplicates("uprn", keep="last"); kind, area = put(u["u"], u["order"], f.uprn, f.kind, -1, "int8"), put(u["u"], u["order"], f.uprn, f.area, np.nan, "float32"); del f
    f = pq.read_table(CACHE / "own_floor.parquet", filters=w).to_pandas().groupby(["key", "u"], sort=False).p.max().reset_index().sort_values(["key", "p"], ascending=[True, False]); f["z"] = f.groupby("key").cumcount(); f = f[f.z < 3]; key = z["key"]
    o = np.argsort(key); s = key[o]; i = np.minimum(np.searchsorted(s, f.key.to_numpy()), len(s) - 1); h = s[i] == f.key.to_numpy(); r, c = o[i[h]], f.z.to_numpy()[h]; cu, cp = np.full((len(key), 3), -1, "int64"), np.zeros((len(key), 3), "float32"); cu[r, c], cp[r, c] = f.u.to_numpy()[h], f.p.to_numpy()[h]
    return dict(kind=kind, area=area, cu=cu, cp=cp)


# ---------------------------------------------------------------------------------------------------- the evidence
@nb.njit(cache=True)
def find(U, lo, hi, x):
    while lo < hi:
        m = (lo + hi) >> 1
        if U[m] < x:
            lo = m + 1
        else:
            hi = m
    return lo


@nb.njit(parallel=True, cache=True)
def pairs(rows, ptr, out, prow, pu, gid_lo, gid_hi, num, name, pc, pt, off, cu, cp, U, UK, ulo, uhi, pclo, pchi, pcorder, W1, W2):
    """rows: the homes wanted, as rows of the street order. out: one line for each of them with each property in its postcode."""
    for q in nb.prange(len(rows)):
        r = rows[q]; P = pc[r]; a, b = ulo[P], uhi[P]; glo, ghi = gid_lo[r], gid_hi[r]; na = num[r]
        lo = r                                                                     # the neighbours in the street, within the wide window
        while lo > glo and na - num[lo - 1] <= W2 and r - lo < 60:
            lo -= 1
        hi = r + 1
        while hi < ghi and num[hi] - na <= W2 and hi - r < 60:
            hi += 1
        if na < 0:
            lo = r; hi = r + 1
        for j in range(a, b):
            k = ptr[q] + j - a; u = U[j]; F = out[k]; F[:] = 0; prow[k] = q; pu[k] = j
            for s in range(4):                                                     # the property number moves by the house number, by half of it (one side of the street), and the same falling
                sg = 1 if s < 2 else -1; half = (s % 2) == 1; ne = 0.; nc = 0.; no = 0.; we = 0.; wc = 0.; wo = 0.; ce = 0.; cc = 0.; co = 0.; de = 0.; dc = 0.; do = 0.
                for n in range(lo, hi):
                    d = num[n] - na
                    if n == r or d == 0 or (half and d % 2 != 0):
                        continue
                    v = u + sg * (d // 2) if half else u + sg * d; Q = pc[n]; c = ulo[Q]; e = uhi[Q]; i = find(U, c, e, v); x = 0.
                    if i < e and U[i] == v:                                        # a property stands where this neighbour should be
                        x = .6 if UK[i] < 0 else (1. if UK[i] == pt[n] else .15)
                    y = 0.; ty = 0.
                    for z in range(3):
                        if cu[n, z] >= 0:
                            ty += cp[n, z]
                            if cu[n, z] == v:
                                y = cp[n, z]
                    o = 0.; to = 0.
                    if off[n] >= 0:
                        to = 1.; o = 1. if off[n] == v else 0.
                    we += x; ce += 1; wc += y; cc += ty; wo += o; co += to
                    if abs(d) <= W1:
                        ne += x; de += 1; nc += y; dc += ty; no += o; do += to
                F[s * 6] = ne / de if de > 0 else np.nan; F[s * 6 + 1] = nc / dc if dc > 0 else np.nan; F[s * 6 + 2] = no / do if do > 0 else np.nan
                F[s * 6 + 3] = we / ce if ce > 0 else np.nan; F[s * 6 + 4] = wc / cc if cc > 0 else np.nan; F[s * 6 + 5] = wo / co if co > 0 else np.nan
            B = 24
            for z in range(3):
                if cu[r, z] == u:
                    F[B] = cp[r, z]
            F[B + 1] = -1 if UK[j] < 0 else (1 if UK[j] == pt[r] else 0)
            g1 = 1e12; g2 = 1e12; upw = 0.; tot = 0.; cup = 0.; ctot = 0.           # neighbours with an official answer: how near in number, and how far from where the numbering would put it
            for n in range(lo, hi):
                if n == r:
                    continue
                d = num[n] - na
                if off[n] >= 0:
                    t = u - off[n]; g1 = min(g1, abs(t)); g2 = min(g2, min(min(abs(t + d), abs(2 * t + d) / 2), min(abs(t - d), abs(2 * t - d) / 2)))
                    if d != 0:
                        tot += 1; upw += 1. if (off[n] > u) == (d > 0) else 0.
                for z in range(3):
                    if cu[n, z] >= 0 and d != 0:
                        ctot += cp[n, z]; cup += cp[n, z] if (cu[n, z] > u) == (d > 0) else 0.
            F[B + 2] = np.log1p(g1) if g1 < 1e12 else np.nan; F[B + 3] = np.log1p(g2) if g2 < 1e12 else np.nan
            F[B + 4] = upw / tot if tot > 0 else np.nan; F[B + 5] = cup / ctot if ctot > 0 else np.nan
            m = 0.; nn = 0.; cn = 0.                                               # others in the postcode with a claim on this property, and the order of the named houses
            for w in range(pclo[P], pchi[P]):
                n = pcorder[w]
                if n == r:
                    continue
                if off[n] == u:
                    m = 1.
                for z in range(3):
                    if cu[n, z] == u:
                        m = max(m, cp[n, z])
                if na < 0 and name[n] >= 0 and name[n] != name[r]:
                    if off[n] >= 0:
                        cn += 1; nn += 1. if (off[n] > u) == (name[n] > name[r]) else 0.
                    for z in range(3):
                        if cu[n, z] >= 0:
                            cn += cp[n, z]; nn += cp[n, z] if (cu[n, z] > u) == (name[n] > name[r]) else 0.
            F[B + 6] = m; F[B + 7] = (j - a) / max(1, b - a - 1); F[B + 8] = (r - glo) / max(1, ghi - glo - 1) if na >= 0 else np.nan; F[B + 9] = b - a; F[B + 10] = pchi[P] - pclo[P]; F[B + 11] = tot; gap = 1e12
            if j > a:
                gap = min(gap, u - U[j - 1])
            if j < b - 1:
                gap = min(gap, U[j + 1] - u)
            F[B + 12] = np.log1p(gap) if gap < 1e12 else np.nan; F[B + 13] = nn / cn if cn > 0 else np.nan


@nb.njit(parallel=True, cache=True)
def against_the_postcode(v, ptr):
    out = np.empty(len(v), np.float32)
    for q in nb.prange(len(ptr) - 1):
        a, b = ptr[q], ptr[q + 1]
        if b > a:
            out[a:b] = v[a:b] - np.nanmedian(v[a:b])
    return out


def table(rows, z, u, c, now):
    """The evidence for each of these homes with each property in its postcode, as known at month `now` (T_TEST: before the later sale)."""
    n = (z["uhi"] - z["ulo"])[z["pc"][rows]]; ptr = np.r_[0, np.cumsum(n)]; M = int(ptr[-1]); X = np.empty((M, len(NAMES)), "float32"); q, j = np.empty(M, "int32"), np.empty(M, "int32"); B = np.empty((M, NB), "float32")
    pairs(rows, ptr, B, q, j, z["lo"], z["hi"], z["num"], z["name"], z["pc"], z["pt"], z["off"], c["cu"], c["cp"], u["u"], c["kind"], z["ulo"], z["uhi"], z["pclo"], z["pchi"], z["po"], NEAR, WIDE); X[:, :NB] = B; del B
    then = now <= T_TEST; adj, last = (z["adj_then"], z["m_then"]) if then else (z["adj"], z["m"]); area, plot = c["area"][j], u["plot"][j]; r = rows[q]
    for i, v in enumerate((area, plot, u["pn"][j], against_the_postcode(area, ptr), against_the_postcode(plot, ptr), adj[r], z["pt"][r], z["name"][r] >= 0, z["flat"][r], z["m0"][r] / 12, z["new0"][r], adj[r] - area, z["num"][r], now - last[r])):
        X[:, NB + i] = v
    return X, q, j, ptr


@nb.njit(parallel=True, cache=True)
def sizes(p, v, ptr):
    """For each home, the sizes with half and four fifths of its chance at or below them, and the share of its chance on properties whose size is known."""
    n = len(ptr) - 1; out = np.full((n, 3), np.nan, np.float32)
    for q in nb.prange(n):
        a, b = ptr[q], ptr[q + 1]; k = np.flatnonzero(np.isfinite(v[a:b])); w = p[a:b][k]; s = w.sum(); al = p[a:b].sum(); out[q, 2] = s / al if al > 0 else 0
        if s > 0:
            x = v[a:b][k]; o = np.argsort(x); t = np.cumsum(w[o]) / s
            for i, c in enumerate((.5, .8)):
                out[q, i] = x[o[min(np.searchsorted(t, c), len(o) - 1)]]
    return out


def share_out(p, q, j, n, rounds=12):
    """The chances of each home's properties, so that they add up over the home and no property is promised to more than one home."""
    j = j - j.min(); p = p / np.maximum(np.bincount(q, p, n), .5)[q]; goal = np.bincount(q, p, n)
    for _ in range(rounds):
        p = p / np.maximum(np.bincount(j, p), 1)[j]; s = np.bincount(q, p, n); p = p * np.minimum(goal / np.maximum(s, 1e-9), 3)[q]
    return np.minimum(p / np.maximum(np.bincount(j, p), 1)[j], 1)


def kinds(z, r):
    return np.where(z["flat"][r], 2, np.where(z["num"][r] < 0, 1, 0))


def blocks(z, use, size=100_000):
    """Homes in postcode order, in blocks that never split a postcode."""
    r = z["po"][use[z["po"]]]; pc = z["pc"][r]; a = 0
    while a < len(r):
        b = min(a + size, len(r))
        while b < len(r) and pc[b] == pc[b - 1]:
            b += 1
        yield r[a:b]; a = b


def answers(model, z, u, c, now, use, shared=True):
    """The likeliest property for each home, how likely, and the sizes that follow."""
    out = []
    for r in blocks(z, use):
        X, q, j, ptr = table(r, z, u, c, now); p = model.predict(X, num_threads=4); known = z["off"][r]; got = known >= 0; hit = got[q]
        p = np.where(hit, u["u"][j] == known[q], p); taken = np.unique(j[hit & (p == 1)]); p[~hit & np.isin(j, taken)] = 0        # an official answer is final, and nobody else's
        n = len(r); p = share_out(p, q, j, n) if shared else p / np.maximum(np.bincount(q, p, n), .5)[q]
        o = np.lexsort((-p, q)); top = o[np.searchsorted(q[o], np.arange(n))]; house = z["pt"][r] < 3; own = u["pn"][j] <= 2; P = sizes(p, np.where(own & house[q], u["plot"][j], np.nan).astype("float32"), ptr); A = sizes(p, c["area"][j], ptr)
        out.append(pd.DataFrame({"r": r, "uprn": u["u"][j[top]], "p": p[top].astype("float32"), "plot": P[:, 0], "plot_hi": P[:, 1], "area": A[:, 0], "known_plot": P[:, 2], "known_area": A[:, 2]}))
    return pd.concat(out, ignore_index=True)


def load():
    z, u = dict(np.load(WORK / "addresses.npz")), dict(np.load(WORK / "properties.npz")); n = (z["uhi"] - z["ulo"])[z["pc"]]; z["fits"] = (n > 0) & (n < MOST); return z, u


def learn(z, u, c, rows):
    X, q, j, _ = table(rows, z, u, c, T_TEST); return lgb.train(PAR, lgb.Dataset(X, u["u"][j] == z["off"][rows][q], feature_name=NAMES, free_raw_data=True), ROUNDS)


def miss(d, v, w):
    """How near the sizes drawn from a home's likeliest properties come, for homes we could not place."""
    e = np.abs(np.exp(d[v] - d[w]) - 1).dropna(); return {"homes": len(e), "typical_miss": round(float(e.median()), 4), "within_20": round(float((e < .2).mean()), 4)}


def cuts(d):
    """For each kind, how sure an answer must be for answers that sure to be right RIGHT of the time."""
    out = {}
    for k, g in d.groupby("kind"):
        g = g.sort_values("p", ascending=False); ok = np.flatnonzero((g.y.expanding().mean() >= RIGHT).to_numpy()); m = ok.max() if len(ok) else -1
        out[int(k)] = {"homes": len(g), "top_right": round(float(g.y.mean()), 4), "cut": round(float(g.p.iloc[m]), 4) if m >= 0 else 1.01, "placed": round((m + 1) / len(g), 4)}
    return out


def test():
    """On a tenth of the country's sectors, with half their official answers hidden: would we have found the home's property?"""
    z, u = load(); c = certificates(z, u, T_TEST); truth = z["off"].copy(); say("read"); h = lambda v, n: pd.util.hash_array(v.astype("int64")) % n               # noqa: E731
    inn = h(z["sec"], 10)[z["pc"]] == 9; ask = (truth >= 0) & z["fits"] & (z["m_then"] >= 0); hide = inn & ask & (h(z["key"], 2) == 0); z["off"] = np.where(hide, -1, truth)
    m = learn(z, u, c, np.flatnonzero(ask & ~inn)); say("fitted without the tenth"); R = {}; today = certificates(z, u)["area"]
    for name, shared in (("shared_out", True),):                                   # without sharing out (shared=False) 64.7% were placed instead of 68.4%
        a = answers(m, z, u, c, T_TEST, inn & z["fits"], shared); a = a[hide[a.r]]; r = a.r.to_numpy(); a["y"], a["kind"], a["pt"] = a.uprn.to_numpy() == truth[r], kinds(z, r), z["pt"][r]; real = put_at(u, truth[r], np.where(u["pn"] <= 2, u["plot"], np.nan)); a["true"] = np.where(a.pt < 3, real, np.nan)
        g = a[np.isfinite(a.true)]; e = np.abs(np.exp(g["plot"] - g.true) - 1); K = cuts(a); a["real_area"] = put_at(u, truth[r], today); placed = a.p >= a.kind.map({k: v["cut"] for k, v in K.items()})
        R[name] = {"homes": len(a), "top_right": round(float(a.y.mean()), 4), "placed": round(float(placed.mean()), 4), "placed_right": round(float(a.y[placed].mean()), 4), "kinds": K, "not_placed": {v: miss(a[~placed & (a["known_" + v] >= KNOWN)], v, w) for v, w in (("plot", "true"), ("area", "real_area"))}, "floor": miss(a[a.known_area >= KNOWN], "area", "real_area"), "detached": [round(float(a.y[a.pt == 0].mean()), 4), round(float(placed[a.pt == 0].mean()), 4)],
                   "said_and_true": a.groupby(pd.cut(a.p, [0, .2, .4, .6, .8, .9, .95, 1.01]), observed=True).agg(said=("p", "mean"), true=("y", "mean"), n=("y", "size")).round(3).to_numpy().tolist(),
                   "plot": {"homes": len(g), "typical_miss": round(float(e.median()), 4), "within_20": round(float((e < .2).mean()), 4), "within_33": round(float((e < .33).mean()), 4),
                            **{f"at_{t}": {"true": round(float((g.true >= np.log(t)).mean()), 4), **{n: [round(float((g.true >= np.log(t))[g[v] >= np.log(t)].mean()), 3), round(float((g[v] >= np.log(t))[g.true >= np.log(t)].mean()), 3)] for n, v in (("likely", "plot"), ("possible", "plot_hi"))}} for t in (1000, 2000, 4000)}}}
        say(name, json.dumps(R[name]))
    z["off"] = truth; f = learn(z, u, c, np.flatnonzero(ask)); f.save_model(str(MODEL)); large = json.load(open(REPORT)).get("large_plots") if REPORT.exists() else None; json.dump({**R, "learned_from": int(ask.sum()), "right": RIGHT, **({"large_plots": large} if large else {})}, open(REPORT, "w"), indent=1); say("model saved")


def large():
    """The same for big plots, over the whole country, because a tenth of it holds too few. Only homes in a postcode with such a plot can have
    one or be given one, so only those are worked out. Half the sectors are tested on what the other half teaches, then the reverse."""
    z, u = load(); c = certificates(z, u, T_TEST); truth = z["off"].copy(); h = lambda v, n: pd.util.hash_array(v.astype("int64")) % n; big = (u["pn"] <= 2) & (u["plot"] >= np.log(2000)); n = np.r_[0, np.cumsum(big)]; has = (n[z["uhi"]] - n[z["ulo"]] > 0)[z["pc"]]; del n         # noqa: E731
    ask = (truth >= 0) & z["fits"] & (z["m_then"] >= 0); out = []; say("read")
    for k in (0, 1):
        inn = h(z["sec"], 2)[z["pc"]] == k; hide = inn & ask & (h(z["key"], 2) == 0); z["off"] = np.where(hide, -1, truth); m = learn(z, u, c, np.flatnonzero(ask & ~inn)); house = hide & has & (z["pt"] < 3)
        near = np.zeros(len(z["pclo"]), bool); near[z["pc"][house]] = True; use = near[z["pc"]] & z["fits"] & has; a = answers(m, z, u, c, T_TEST, use); a = a[house[a.r]]; a["true"] = put_at(u, truth[a.r.to_numpy()], np.where(u["pn"] <= 2, u["plot"], np.nan)); out.append(a[np.isfinite(a.true)]); say(f"half {k + 1}: {use.sum():,} homes worked out")
    a = pd.concat(out); R = {"homes": len(a)}
    for t in (2000, 4000, 8000):
        T = a.true >= np.log(t); R[f"at_{t}"] = {"homes": int(T.sum()), **{n: {"right": round(float(T[a[v] >= np.log(t)].mean()), 3), "found": round(float((a[v] >= np.log(t))[T].mean()), 3)} for n, v in (("likely", "plot"), ("possible", "plot_hi"))}}
    d = json.load(open(REPORT)); d["large_plots"] = R; json.dump(d, open(REPORT, "w"), indent=1); say(json.dumps(R))


def put_at(u, x, v):
    s = u["u"][u["order"]]; i = np.minimum(np.searchsorted(s, x), len(s) - 1); return np.where(s[i] == x, v[u["order"][i]], np.nan)


def place():
    z, u = load(); live = json.load(open(CACHE / "live.json")); now = max(int(z["m"].max()) + 1, T_TEST + 1); c = certificates(z, u); say("read; sales to", live.get("sales_to"))
    a = answers(lgb.Booster(model_file=str(MODEL)), z, u, c, now, z["fits"]); r = a.r.to_numpy(); a.insert(0, "key", z["key"][r]); a["kind"] = kinds(z, r).astype("int8"); cut = {int(k): v["cut"] for k, v in json.load(open(REPORT))["shared_out"]["kinds"].items()}
    ok = a.p >= a.kind.map(cut); a.drop(columns="r").to_parquet(CACHE / "home_place.parquet", index=False); say(f"{len(a):,} addresses; placed {ok.mean():.1%}", ok.groupby(a.kind).mean().round(3).to_dict(), f"; promised twice {a[ok].uprn.duplicated().mean():.3%}")


if __name__ == "__main__":
    {"build": build, "test": test, "large": large, "place": place}[sys.argv[1]]()
