"""Can we pick out owners who will sell soon and for less than market value?

"Under value" here is the price paid against the price the site would have shown before the sale: price_model.py's own design,
fitted only on earlier cut-offs and on other homes, then moved to the month of the sale with the repeat-sales index. Most such
gaps are the estimate's own error or a home in poor order, so `test` also follows the same homes to their next sale: what has
gone by then was a real discount or has been put right since, what is left was never there.

Scored on 1 October of each year, on the tenth of homes never used to fit the live sale model (chance_days.py), from what was
known that day. Years up to y - 2 teach, year y tests. The target is the live score's own: a sale completing 6 to 18 months on.

    python research/src/under_value.py catb  <folder>     category B entries (repossessions, sales to companies), streamed from the
                                                          Land Registry: home number, month, price. No address is kept
    python research/src/under_value.py build <folder>     values every home on every day; home-level working files go to /dev/shm
    python research/src/under_value.py score <folder>     fits on earlier years and scores later ones; then `lean <folder>`
    python research/src/under_value.py test  <folder>     writes outputs/signals/UNDER_VALUE.json
    python research/src/under_value.py report             writes outputs/signals/UNDER_VALUE.md from it

Not used: who lives in an area by ethnicity or religion. Planning data is for research only, so it is tried on its own.
"""
import io
import json
import subprocess
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import price_model as PM

SHM, OUT = Path("/dev/shm/under_value"), Path("research/outputs/signals"); T0 = time.time(); NONE = 999
DAYS, FULL = range(2009, 2025), range(2019, 2025)                       # values from 2009 for the next-sale check; every home from 2019, a sample of those not sold 2015 to 2018
PAR = {**PM.PAR, "objective": "quantile", "alpha": .5, "learning_rate": .08, "num_threads": 2}
PLACE = {"area": ["imd_rank", "rural", "n_addresses"], "access": ["km_rail", "km_a_road"], "amenity": ["km_sea", "km_park"], "crime": ["crime_all"],
         "people": ["own_outright", "own_mortgage", "social_rent", "private_rent", "age_65_74", "age_75_84", "age_85_plus", "hh_alone_65", "unemployed", "bad_health"],
         "stock": ["built_pre1919", "built_1945_64", "built_1965_82", "built_2000_09", "band_fgh", "flats", "detached", "bungalows"], "pd": ["price_m2", "listed_share"]}
EVENTS = ["dec_months", "dec_owned", "b_months", "b_since", "b_ratio", "b_before", "c_sale", "c_sale_n", "c_rent", "c_any", "grow12", "grow36"]
SIDE = ["bk_months", "plan_months", "plan_n", "plan_refused", "plan_extension"]


def say(*a):
    print(f"{time.time() - T0:5.0f} s {int(open('/proc/self/statm').read().split()[1]) * 4096 / 1e9:.1f} GB", *a, flush=True)


def catb(folder):
    names = ["tid", "price", "date", "postcode", "ptype", "is_new", "duration", "paon", "saon", "street", "locality", "town", "district", "county", "ppd_cat", "status"]; out = []
    for y in range(2013, 2027):
        b = subprocess.run(f"set -o pipefail; curl -sS --fail --retry 4 --retry-delay 20 -A research-client/1.0 https://price-paid-data.publicdata.landregistry.gov.uk/pp-{y}.csv | grep -E '\"B\",\"[A-Z]\"\\s*$'", shell=True, executable="/bin/bash", check=True, capture_output=True).stdout
        d = pd.read_csv(io.BytesIO(b), header=None, names=names, keep_default_na=False, na_values=[], usecols=["price", "date", "postcode", "ptype", "paon", "saon", "ppd_cat", "status"], dtype={"price": "int64", "postcode": "string", "paon": "string", "saon": "string"})
        d = d[(d.ppd_cat == "B") & (d.ptype != "O") & (d.price > 0) & (d.postcode.str.len() >= 5) & (d.status != "D")]; pc = d.postcode.str.strip().str.upper(); key = pc + "|" + d.paon.str.strip().str.upper() + "|" + d.saon.str.strip().str.upper()      # as build_dataset.py
        ts = pd.to_datetime(d.date, format="%Y-%m-%d %H:%M"); out.append(pd.DataFrame({"key": pd.util.hash_array(key.to_numpy(dtype=object)).astype("int64"), "m": PM.month(ts.dt.year, ts.dt.month).astype("int16").to_numpy(), "price": d.price.to_numpy("int64"), "ptype": d.ptype.map({"D": 0, "S": 1, "T": 2, "F": 3}).astype("int8").to_numpy()})); say(y, f"{len(d):,}")
    pd.concat(out, ignore_index=True).sort_values(["key", "m"], ignore_index=True).to_parquet(Path(folder) / "catb.parquet", index=False)


class Sales(PM.Sales):
    """price_model.py's sales for half the postcode areas at a time, with the certificates held small: 3 GB, not 6."""
    def __init__(self, half):
        d = pd.read_parquet(PM.TX, columns=["postcode"]).postcode; names = self.names = d.cat.categories.astype(str); pc = d.cat.codes.to_numpy("int32"); del d; s = pd.Series(names); self.pc_sec, sec = pd.factorize(s.str[:-2]); self.pc_dist, dist = pd.factorize(s.str.split(" ").str[0]); self.pc_area, area = pd.factorize(s.str.extract(r"^([A-Z]+)")[0])
        self.n_sec, self.n_dist, self.n_area = len(sec), len(dist), len(area); self.areas = set(np.asarray(area)[half::2]); k = np.isin(pc, np.nonzero(np.isin(self.pc_area, np.arange(half, len(area), 2)))[0]); self.pc = pc[k]; del pc, s; get = lambda c: pd.read_parquet(PM.TX, columns=[c])[c].to_numpy()[k]      # noqa: E731
        self.key = get("key"); self.m = PM.month(get("year").astype("int32"), get("month").astype("int32")).astype("int32"); self.lp = np.log(get("price").astype("float64")).astype("float32"); self.type = pd.read_parquet(PM.TX, columns=["ptype"]).ptype.astype(str).map({"D": 0, "S": 1, "T": 2, "F": 3}).to_numpy("int8")[k]; self.new, self.lease = get("is_new"), get("leasehold")
        self.same = np.r_[False, self.key[1:] == self.key[:-1]]; assert (np.diff(self.m)[self.same[1:]] >= 0).all(), "a home's sales are not in order"; G = pd.read_parquet("research/data/geo_postcode.parquet", columns=["postcode", "lat", "lon", "nox", "pc_within_1km", "km_town", "km_major"]).drop_duplicates("postcode").set_index("postcode").reindex(names)
        self.geo = {c: G[c].to_numpy("float32") for c in G}; self.grp = (self.pc_area[self.pc] * 2 + (self.type == 3)).astype("int32"); self.half = half; self.load_floors()

    def load_floors(self):
        u = pq.read_table("research/data/onsud/uprn_postcode.parquet", columns=["uprn", "postcode"], read_dictionary=["postcode"]); uu = u["uprn"].to_numpy(); d = u["postcode"].combine_chunks(); at = pd.Index(self.names).get_indexer(pd.Index(d.dictionary.to_pylist())); up = at[d.indices.to_numpy(zero_copy_only=False)].astype("int32"); del u, d
        o = np.argsort(uu, kind="stable"); uu, up = uu[o], up[o]; del o; C = {c: [] for c in ("code", "area", "age", "score", "g")}; f = pq.ParquetFile(PM.CACHE / "floor.parquet")
        for g in range(f.num_row_groups):
            t = f.read_row_group(g, columns=["uprn", "m", "area", "age", "score", "kind"]); q = t["uprn"].to_numpy(); i = np.minimum(np.searchsorted(uu, q), len(uu) - 1); pc = np.where(uu[i] == q, up[i], -1); k = pc >= 0; k &= self.pc_area[pc] % 2 == self.half
            C["code"].append((q * 512 + t["m"].to_numpy())[k]); C["area"].append(t["area"].to_numpy()[k].astype("float16")); C["age"].append(t["age"].to_numpy()[k].astype("float16")); C["score"].append(t["score"].to_numpy()[k].astype("float16")); C["g"].append((pc * 4 + t["kind"].to_numpy())[k].astype("int32"))
        self.cert = {c: np.concatenate(v) for c, v in C.items()}; assert (np.diff(self.cert["code"]) >= 0).all(); self.floor = True; del uu, up, C
        w = pd.read_parquet(PM.CACHE / "own_floor.parquet"); k = np.searchsorted(self.key, w.key.to_numpy(), "left"); self.own_u, self.own_p = np.full(len(self.key), -1, "int64"), np.zeros(len(self.key), "float32"); here = np.zeros(len(w), bool)
        for a in range(12):                                                 # the sale of that home in that month
            j = np.minimum(k + a, len(self.key) - 1); hit = (self.key[j] == w.key.to_numpy()) & (self.m[j] == w.m.to_numpy()); self.own_u[j[hit]], self.own_p[j[hit]] = w.u.to_numpy()[hit], w.p.to_numpy()[hit]; here |= hit
        self.first = np.maximum.accumulate(np.where(self.same, 0, np.arange(len(self.key), dtype="int32"))); say(f"certificates {len(self.cert['g']):,}; sales with a likely property {here.mean():.1%}")

    def owner(self, rows):
        """The surest match among the home's sales so far."""
        best, u, at, live = np.zeros(len(rows), "float32"), np.full(len(rows), -1, "int64"), rows.copy(), np.ones(len(rows), bool)
        while live.any():
            b = live & (self.own_p[at] > best); best[b], u[b] = self.own_p[at[b]], self.own_u[at[b]]; live &= at > self.first[rows]; at = np.where(live, at - 1, at)
        return u, best

    def cert_at(self, u, T):
        """The property's last certificate by month T: its row, or -1."""
        i = np.searchsorted(self.cert["code"], u * 512 + np.asarray(T), "right") - 1; return np.where((i >= 0) & (self.cert["code"][np.maximum(i, 0)] // 512 == u) & (u >= 0), i, -1)

    def sizes(self, T, rows):
        C = self.cert; code = C["code"]; k = np.nonzero((code % 512 <= T) & np.r_[(code[1:] // 512 != code[:-1] // 512) | (code[1:] % 512 > T), True])[0]; F = {}
        g = self.pc[rows].astype("int64") * 4 + self.type[rows]; ug = np.unique(g); k = k[np.isin(C["g"][k], ug)]
        if len(k) == 0:                                                     # before the certificates began
            return {c: np.full(len(rows), 0 if c in ("pct_certs", "own_sure") else np.nan, "float32") for c in PM.FLOOR}
        gg, a = C["g"][k], C["area"][k]; o = np.lexsort((a, gg)); gg, a, age = gg[o], a[o], C["age"][k][o]; s, e = np.searchsorted(gg, ug), np.searchsorted(gg, ug, "right"); n = e - s
        at = lambda q: np.where(n > 0, a[np.minimum(s + np.round(q * np.maximum(n - 1, 0)).astype(int), len(a) - 1)], np.nan); med = at(.5); spread = at(.8) - at(.2); ok = np.isfinite(age); c1, c2 = np.r_[0, np.cumsum(np.where(ok, age, 0).astype("float64"))], np.r_[0, np.cumsum(ok)]      # noqa: E731
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = (c1[e] - c1[s]) / (c2[e] - c2[s])
        j = np.searchsorted(ug, g); F["pct_m2"], F["pct_m2_spread"], F["pct_age"], F["pct_certs"] = med[j], spread[j], mean[j], n[j]; u, best = self.owner(rows); i = self.cert_at(u, T); f = np.minimum(np.searchsorted(code, u * 512), len(code) - 1); has = i >= 0
        val = lambda c, i: np.where(has, C[c][np.maximum(i, 0)].astype("float32"), np.nan); F["own_m2"], F["own_age"], F["own_score"], F["own_sure"] = val("area", i), val("age", i), val("score", i), np.where(has, best, 0); F["own_rel"], F["own_grown"] = F["own_m2"] - F["pct_m2"], F["own_m2"] - val("area", f)      # noqa: E731
        return {c: np.asarray(F[c], "float32") for c in PM.FLOOR}


class Dated:
    """Dated events by home: the last one in a stretch of months, and how many."""
    def __init__(self, key, m, **more):
        o = np.lexsort((m, key)); self.key, self.m, self.more = np.asarray(key)[o], np.asarray(m, "int32")[o], {c: np.asarray(v)[o] for c, v in more.items()}; self.u, self.s = np.unique(self.key, return_index=True); self.code = np.repeat(np.arange(len(self.u), dtype="int64"), np.diff(np.r_[self.s, len(self.key)])) * 1000 + self.m

    def last(self, key, lo, hi):
        """(row of the last event with lo <= month <= hi, or -1; how many)"""
        j = np.minimum(np.searchsorted(self.u, key), len(self.u) - 1); ok = self.u[j] == key; a, b = np.searchsorted(self.code, j * 1000 + np.maximum(lo, 0), "left"), np.searchsorted(self.code, j * 1000 + np.maximum(hi, 0), "right"); n = np.where(ok, np.maximum(b - a, 0), 0); return np.where(n > 0, b - 1, -1), n

    def first(self, key, lo, hi):
        r, n = self.last(key, lo, hi); return np.where(n > 0, r - n + 1, -1)


def certificates(want):
    """Certificates lodged for a sale or for letting, for the properties wanted."""
    import glob
    out = []
    for f in sorted(glob.glob("research/data/epc/certificates_*.parquet")):
        d = pd.read_parquet(f, columns=["uprn", "lodged", "transaction"]); d = d[np.isin(d.uprn.to_numpy(), want)]; t = d.transaction.astype(str).to_numpy(); out.append((d.uprn.to_numpy(), PM.month(d.lodged.dt.year, d.lodged.dt.month).to_numpy(), np.where(t == "Marketed sale", 1, np.where(t == "Rental", 2, 0))))
    u, m, k = (np.concatenate([o[i] for o in out]) for i in range(3)); return {"any": Dated(u, m), "sale": Dated(u[k == 1], m[k == 1]), "rent": Dated(u[k == 2], m[k == 2])}


def planning():
    """Applications by home: month, refused or not, an extension or not. Streamed: the table is large."""
    f = pq.ParquetFile("research/data/planning/applications.parquet"); out = []
    for g in range(f.num_row_groups):
        d = f.read_row_group(g, columns=["key", "start", "state", "job_extension", "on_sale_record"]).to_pandas(); d = d[d.key.notna() & d.on_sale_record.fillna(False).astype(bool)]; d = d[np.abs(d.key.astype("int64")) % 100 < 10]; s = pd.to_datetime(d.start, errors="coerce"); k = s.notna()
        out.append(pd.DataFrame({"key": d.key[k].astype("int64"), "m": PM.month(s[k].dt.year, s[k].dt.month), "refused": (d.state[k] == "refused").to_numpy(), "ext": d.job_extension[k].fillna(False).astype(bool)}))
    d = pd.concat(out); d = d[d.m >= 60]; say(f"planning applications on the test homes {len(d):,}"); return Dated(d.key, d.m), Dated(d.key[d.refused], d.m[d.refused]), Dated(d.key[d.ext], d.m[d.ext])


def cohort(S, T, end):
    nxt = np.r_[S.same[1:], False]; nm = np.where(nxt, np.r_[S.m[1:], 0], 9999).astype("int32"); return nxt, nm, nxt & (S.m <= T) & (nm >= T + 7) & (nm < T + 19), S.index(T), S.index(min(T + 18, end))


def build(folder, *years):
    """Two passes over each half of the country: first what teaches the values, then the days themselves."""
    years = [int(y) for y in years] or list(DAYS); SHM.mkdir(exist_ok=True); cuts = sorted({y - b for y in years for b in (2, 3, 4)}); taught = {c: [] for c in cuts}; rng = np.random.default_rng(3); end = PM.month(2026, 11)
    for half in (0, 1):
        S = Sales(half); say("half", half, f"{len(S.key):,} sales to {int(S.m.max())}"); test = np.abs(S.key) % 100 < 10
        for c in cuts:                                                      # homes outside the tested tenth
            T = PM.month(c, 9); _, _, coh, I, J = cohort(S, T, end); r = np.nonzero(coh & ~test)[0]; r = np.sort(rng.choice(r, min(len(r), 130_000), replace=False)); X = S.features(T, I, r); g = S.grp[r + 1]; t = S.lp[r + 1] - (J[g, S.m[r + 1]] - J[g, T]) - X["last"].to_numpy(); k = np.abs(t) < 1.6; taught[c].append((X[k], t[k]))
        del S, X
    M = {}
    for y in years:
        use = [p for c in (y - 4, y - 3, y - 2) for p in taught[c]]; M[y] = lgb.train(PAR, lgb.Dataset(pd.concat([p[0] for p in use]), np.concatenate([p[1] for p in use])), 300).model_to_string()
    del taught; say("values taught"); got = {y: [] for y in years}; cols = [(f, c) for f, v in PLACE.items() for c in v]; about = SHM / "about.json"; info = json.load(open(about))["days"] if about.exists() else {}
    nd = lambda f: pd.read_parquet(f, columns=["key", "ym"]); d = nd("research/data/gazette/linked_live.parquet"); dec = Dated(d.key, d.ym - 1995 * 12); d = nd("research/data/gazette_bankruptcy/linked_live.parquet"); bank = Dated(d.key, d.ym - 1995 * 12)      # noqa: E731
    b = pd.read_parquet(Path(folder) / "catb.parquet"); B = Dated(b.key, b.m, lp=np.log(b.price.to_numpy("float64")), type=b.ptype); plan, ref, ext = planning()
    for half in (0, 1):
        S = Sales(half); test = np.abs(S.key) % 100 < 10; Fin = S.index(end); cert = certificates(np.unique(S.own_u[test & (S.own_u >= 0)])); P = np.column_stack([pd.read_parquet(f"research/data/signals/{f}_postcode.parquet", columns=["postcode", c]).drop_duplicates("postcode").set_index("postcode")[c].reindex(S.names).to_numpy("float32") for f, c in cols]).astype("float16"); say("half", half, "read")
        for y in years:
            got[y].append(a_day(S, y, lgb.Booster(model_str=M[y]), test, end, Fin, dec, bank, B, plan, ref, ext, cert, P))
        del S, cert, P, Fin
    for y in years:
        X, Y = (np.concatenate([g[0] for g in got[y]]) if y >= 2015 else None), {c: np.concatenate([g[1][c] for g in got[y]]) for c in got[y][0][1]}; got[y] = None; np.savez(SHM / f"y_{y}.npz", **Y)
        if X is not None:
            np.save(SHM / f"x_{y}.npy", X)
    for y in DAYS:
        f = SHM / f"y_{y}.npz"
        if f.exists():
            Y = np.load(f); q = np.isfinite(Y["gap"]) & (Y["ahead"] >= 7); gap = Y["gap"][q]; info[str(y)] = {"homes": int(Y["w"].sum()), "sold": int(q.sum()), "typical_miss": round(float(np.median(np.abs(np.expm1(-gap)))), 4), "lean": round(float(np.median(gap)), 4), "under10": round(float((gap <= np.log(.9)).mean()), 4), "over10": round(float((gap >= np.log(1.1)).mean()), 4)}; say(y, info[str(y)])
    json.dump({"cols": PM.FEATS + PM.FLOOR + EVENTS + SIDE + [c for _, c in cols], "days": info}, open(about, "w"), indent=1); say("done")


def a_day(S, y, M, test, end, Fin, dec, bank, B, plan, ref, ext, cert, P):
    """Every tested home on 1 October of year y that sold within 18 months, and a quarter of the rest: value, facts, and what came next."""
    T = PM.month(y, 9); nxt, nm, coh, I, J = cohort(S, T, end); r = np.nonzero(test & (S.m <= T) & (nm > T) & (coh if y < 2015 else True))[0]; w = np.ones(len(r), "float32"); z = None
    if y >= 2015:
        z = np.load(f"research/data/panel3/chance_{y}-10-01.npz"); pick = np.nonzero(np.isin(z["areas"][z["area"]], list(S.areas)))[0]; assert len(pick) == len(r) and (np.abs(np.exp(S.lp[r]) / z["price"][pick] - 1) < .001).all(), "the saved scores do not line up with the sales"
        near = nm[r] < T + 19; keep = near | (np.random.default_rng(y * 2 + S.half).random(len(r)) < .25); w = np.where(near, 1, 4).astype("float32")[keep]; pick, r = pick[keep], r[keep]
    X = S.features(T, I, r); v = X["last"].to_numpy("float64") + M.predict(X, num_threads=2); key, bought = S.key[r], S.m[r]; pc = S.pc[r]; E = {}
    i, _ = dec.last(key, np.full(len(r), T - 23), np.full(len(r), T)); E["dec_months"] = np.where(i >= 0, T - dec.m[i], np.nan); E["dec_owned"] = np.where(i >= 0, dec.m[i] - bought, np.nan)
    i, n = B.last(key, np.maximum(bought + 1, T - 23), np.full(len(r), T)); E["b_months"] = np.where(i >= 0, T - B.m[i], np.nan); E["b_since"] = n; E["b_ratio"] = np.where(i >= 0, B.more["lp"][i] - I[S.grp[r], np.minimum(B.m[i], T)] - v, np.nan); _, E["b_before"] = B.last(key, bought - 24, bought)
    u, sure = S.owner(r); u = np.where(sure >= .5, u, -5); i, n = cert["sale"].last(u, bought + 2, np.full(len(r), T)); known = u > 0; E["c_sale"] = np.where(i >= 0, T - cert["sale"].m[i], np.where(known, 300, np.nan)); E["c_sale_n"] = np.where(known, n, np.nan)
    for c, n_ in (("rent", "c_rent"), ("any", "c_any")):
        i, _ = cert[c].last(u, bought + 2, np.full(len(r), T)); E[n_] = np.where(i >= 0, T - cert[c].m[i], np.where(known, 300, np.nan))
    E["grow12"], E["grow36"] = -I[S.grp[r], T - 12], -I[S.grp[r], T - 36]; i, _ = bank.last(key, np.full(len(r), T - 47), np.full(len(r), T)); E["bk_months"] = np.where(i >= 0, T - bank.m[i], np.nan)
    i, n = plan.last(key, np.maximum(bought + 1, T - 119), np.full(len(r), T)); E["plan_months"], E["plan_n"] = np.where(i >= 0, T - plan.m[i], np.nan), n; E["plan_refused"] = ref.last(key, np.maximum(bought + 1, T - 35), np.full(len(r), T))[1]; E["plan_extension"] = ext.last(key, np.maximum(bought + 1, T - 119), np.full(len(r), T))[1]
    # what happened next: a standard sale, a category B entry, and the next sale after that
    s = np.minimum(r + 1, len(S.key) - 1); near = nm[r] < T + 19; g = S.grp[r]; ms = np.where(near, nm[r], T); gap = np.where(near, S.lp[s] - (J[g, ms] - J[g, T]) - v, np.nan); i = B.first(key, np.full(len(r), T + 1), np.full(len(r), T + 18)); mb = np.where(i >= 0, B.m[i], T); gapb = np.where(i >= 0, B.more["lp"][i] - (J[g, mb] - J[g, T]) - v, np.nan)
    re = near & nxt[s] & (nm[s] < 9999); k = np.minimum(s + 1, len(S.key) - 1); mk = np.where(re, S.m[k], T); back = np.where(re, (S.lp[k] - Fin[S.grp[k], mk]) - (S.lp[s] - Fin[S.grp[s], ms]), np.nan); us, ps = S.owner(s); a, c = S.cert_at(np.where(ps >= .5, us, -5), ms), S.cert_at(np.where(ps >= .5, us, -5), mk); new = (a >= 0) & (c > a) & re
    Y = {"ahead": np.where(near, nm[r] - T, NONE).astype("int16"), "gap": gap.astype("float32"), "ahead_b": np.where(i >= 0, mb - T, NONE).astype("int16"), "gap_b": gapb.astype("float32"), "back": back.astype("float32"), "back_months": np.where(re, mk - ms, NONE).astype("int16"), "v": v.astype("float32"), "w": w,
         "grew": np.where(new, S.cert["area"][c] - S.cert["area"][a], np.nan).astype("float32"), "greener": np.where(new, S.cert["score"][c] - S.cert["score"][a], np.nan).astype("float32"), "dist": S.pc_dist[pc].astype("int32"), "area": S.pc_area[pc].astype("int16"), "type": S.type[r]}
    if z is not None:
        Y["p"] = z["p"][pick]; assert (z["y"][pick] == ((Y["ahead"] >= 7) & (Y["ahead"] < 19))).mean() > .999
    if y < 2015:
        return None, Y
    X["lat"] -= 53; X["lon"] += 2; say(y, f"{len(r):,} homes"); return np.column_stack([X.to_numpy("float32").astype("float16")] + [np.asarray(E[c], "float32").astype("float16") for c in EVENTS + SIDE] + [P[pc]]), Y


LP = lambda y: np.load(SHM / f"y_{y}.npz")                                                                                 # noqa: E731
CUT10, CUT15, FLOOR_, BOOT = np.log(.9), np.log(.85), np.log(.5), 300     # half the value or less is a part share or a family transfer, not a bargain
FIT = dict(objective="binary", learning_rate=.08, num_leaves=31, min_data_in_leaf=1500, feature_fraction=.6, bagging_fraction=.8, bagging_freq=1, lambda_l2=20., verbose=-1, num_threads=2, seed=5)


def labels(Y, lo=7, hi=18):
    a = Y["ahead"]; g = Y["gap"]; t = (a >= lo) & (a <= hi); real = t & (g > FLOOR_); return {"sold": t, "u10": real & (g <= CUT10), "u15": real & (g <= CUT15), "o10": t & (g >= np.log(1.1))}


def boot(d, *cols):
    """District sums of each column, and 300 redraws of whole districts."""
    n = int(d.max()) + 1; M = np.column_stack([np.bincount(d, weights=c, minlength=n) for c in cols]); R = np.random.default_rng(11).poisson(1, (BOOT, n)); return M.sum(0), R @ M


def span(x):
    return [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]


def share(d, hit, of, w=1.):
    a, b = boot(d, (hit & of) * w, of * w * 1.); return [round(float(a[0] / max(a[1], 1)), 4)] + span(b[:, 0] / np.maximum(b[:, 1], 1))


def resale():
    """Of a gap against our value, how much had gone by the next sale?"""
    Z = {y: LP(y) for y in DAYS}; c = lambda n: np.concatenate([Z[y][n] for y in DAYS]); D = {n: c(n) for n in ("gap", "back", "back_months", "dist", "grew", "greener", "ahead")}; k = (D["ahead"] >= 7) & (D["ahead"] <= 18) & np.isfinite(D["back"]) & (np.abs(D["back"]) < 1.6) & (D["gap"] > FLOOR_) & (D["gap"] < -FLOOR_)
    D = {n: v[k] for n, v in D.items()}; g, b, mo, d = D["gap"].astype("float64"), D["back"].astype("float64"), D["back_months"], D["dist"]; same = np.isfinite(D["grew"]) & (np.abs(D["grew"]) < .05) & (np.abs(D["greener"]) <= 3); seen = np.isfinite(D["grew"]); R = {"sold_again": int(len(g))}

    def back(of, lo, hi):
        z, q = of & (np.abs(g) < .025), of & (g > lo) & (g <= hi)
        if q.sum() < 200:
            return None
        a, B = boot(d, q.astype(float), q * g, q * b, z.astype(float), z * g, z * b); f = lambda m: ((m[..., 2] / m[..., 0] - m[..., 5] / m[..., 3]) / -(m[..., 1] / m[..., 0] - m[..., 4] / m[..., 3])); return {"homes": int(a[0]), "gap": round(float(a[1] / a[0]), 4), "regained": [round(float(f(a)), 3)] + span(f(B))}      # noqa: E731
    bands = {"25% to 50% under": (FLOOR_, np.log(.75)), "15% to 25% under": (np.log(.75), CUT15), "10% to 15% under": (CUT15, CUT10), "5% to 10% under": (CUT10, np.log(.95)), "5% to 10% over": (np.log(1.05), np.log(1.1)), "10% to 25% over": (np.log(1.1), np.log(1.25))}; every = np.ones(len(g), bool)
    R["bands"] = {n: back(every, *v) for n, v in bands.items()}; u = (FLOOR_, CUT10); R["all_under10"] = back(every, *u); R["all_over10"] = back(every, np.log(1.1), -FLOOR_)
    R["when"] = {n: {"under": back((mo >= a) & (mo <= z), *u), "over": back((mo >= a) & (mo <= z), np.log(1.1), -FLOOR_)} for n, a, z in (("Within a year", 0, 12), ("1 to 3 years", 13, 36), ("3 to 5 years", 37, 60), ("Over 5 years", 61, 300))}
    R["certificate"] = {"no change": back(same, *u), "bigger or much greener": back(seen & ((D["grew"] >= .05) | (D["greener"] >= 10)), *u), "no change, over": back(same, np.log(1.1), -FLOOR_)}; return R


def auc(y, s, w):
    o = np.argsort(s, kind="stable"); y, w = y[o], w[o].astype("float64"); below = np.cumsum(np.where(y, 0, w)); return float((w * below)[y].sum() / (w[y].sum() * below[-1]))


def learn(years, cols, of, target, about, rounds=150):
    """Fits on all homes, or on those that sold, from the years given."""
    X, y, w = [], [], []
    for v in years:
        Y = LP(v); L = labels(Y); t = L["sold"] if of == "sellers" else None; k = np.nonzero(t & (Y["gap"] > FLOOR_))[0] if t is not None else np.arange(len(Y["w"])); wt = Y["w"][k]
        X.append(np.load(SHM / f"x_{v}.npy", mmap_mode="r")[k][:, cols].astype("float32")); p = np.clip(Y["p"][k], 1e-5, .999); X[-1] = np.column_stack([X[-1], np.log(p / (1 - p)), Y["v"][k]]); y.append(np.clip(Y["gap"][k], FLOOR_, -FLOOR_) if target == "gap" else L[target][k]); w.append(wt)
    X, y, w = np.concatenate(X), np.concatenate(y).astype("float32"), np.concatenate(w); m = lgb.train({**FIT, **({"min_data_in_leaf": 400} if of == "sellers" else {}), **({"objective": "regression", "learning_rate": .05} if target == "gap" else {})}, lgb.Dataset(X, y, weight=w, feature_name=about, free_raw_data=True), rounds); return m


def predict(m, v, cols, k=None):
    Y = LP(v); A = np.load(SHM / f"x_{v}.npy", mmap_mode="r"); k = np.arange(len(Y["w"])) if k is None else k; out = np.empty(len(k), "float32")
    for a in range(0, len(k), 400_000):
        q = k[a:a + 400_000]; p = np.clip(Y["p"][q], 1e-5, .999); out[a:a + len(q)] = m.predict(np.column_stack([A[q][:, cols].astype("float32"), np.log(p / (1 - p)), Y["v"][q]]), num_threads=2)
    return out


def top(s, frac, w, group=None):
    """The best `frac` of homes, over the country or within each group. A home kept to stand for four counts as four."""
    o = np.argsort(-s, kind="stable") if group is None else np.lexsort((-s, group)); c = np.cumsum(w[o].astype("float64")); t = np.zeros(len(s), bool)
    if group is None:
        t[o[c <= frac * c[-1]]] = True; return t
    g = group[o]; n = np.bincount(g, weights=w[o], minlength=g.max() + 1); before = np.r_[0, np.cumsum(n)[:-1]]; t[o] = c - before[g] <= np.maximum(frac * n[g], 4); return t


def score(folder):
    """Scores every home of each test year and keeps the scores in /dev/shm."""
    C = json.load(open(SHM / "about.json"))["cols"]; price = [C.index(c) for c in PM.FEATS + PM.FLOOR]; ev = price + [C.index(c) for c in EVENTS]; side = ev + [C.index(c) for c in SIDE]; everything = ev + [C.index(c) for v in PLACE.values() for c in v]; nm = lambda k: [C[i] for i in k] + ["live", "value"]; W = {}      # noqa: E731
    for y in FULL:
        past = [v for v in range(2015, y - 1)][-5:]; P = {}
        for n, cols, of, t in (("sell", everything, "all", "sold"), ("u10", everything, "all", "u10"), ("u15", everything, "all", "u15"), ("u10_price", price, "all", "u10"), ("u10_events", ev, "all", "u10"), ("d10", everything, "sellers", "u10"), ("d10_price", price, "sellers", "u10"), ("d10_events", ev, "sellers", "u10")) + ((("u10_side", side, "all", "u10"), ("d10_side", side, "sellers", "u10")) if y == 2019 else ()):
            m = learn(past, cols, of, t, nm(cols)); P[n] = predict(m, y, cols)
            if y == FULL[-1]:
                g = pd.Series(m.feature_importance("gain"), m.feature_name()); W[n] = (g / g.sum()).round(3).sort_values(ascending=False).head(15).to_dict()
        np.savez(SHM / f"s_{y}.npz", **P); say(y, "taught by", past, {n: round(auc(labels(LP(y))["u10"], v, LP(y)["w"]), 4) for n, v in P.items()}, "live", round(auc(labels(LP(y))["u10"], LP(y)["p"], LP(y)["w"]), 4))
    json.dump(W, open(SHM / "weights.json", "w"), indent=1)


def lean(folder):
    """A 10% gap is easy to hit where prices are hard to tell, either way. This asks for the lean: of those who sell, who sells low on average?"""
    C = json.load(open(SHM / "about.json"))["cols"]; price = [C.index(c) for c in PM.FEATS + PM.FLOOR]; ev = price + [C.index(c) for c in EVENTS]; everything = ev + [C.index(c) for v in PLACE.values() for c in v]; nm = lambda k: [C[i] for i in k] + ["live", "value"]; W = {}      # noqa: E731
    for y in FULL:
        past = [v for v in range(2015, y - 1)][-5:]; P = {}
        for n, cols in (("lean", everything), ("lean_price", price), ("lean_events", ev)):
            m = learn(past, cols, "sellers", "gap", nm(cols)); P[n] = predict(m, y, cols); g = pd.Series(m.feature_importance("gain"), m.feature_name()); W[n] = (g / g.sum()).round(3).sort_values(ascending=False).head(15).to_dict()
        np.savez(SHM / f"l_{y}.npz", **P); Y = LP(y); k = labels(Y)["sold"] & (Y["gap"] > FLOOR_); say(y, {n: round(float(np.corrcoef(v[k], np.clip(Y["gap"][k], FLOOR_, -FLOOR_))[0, 1]), 4) for n, v in P.items()})
    json.dump(W, open(SHM / "weights_lean.json", "w"), indent=1)


def facts(X, c, v):
    """Facts known on the day, as yes or no."""
    x = lambda n: X[:, c.index(n)].astype("float32"); mo = x("months"); age = np.where(np.isfinite(x("own_age")), x("own_age"), np.nan); paid = v - x("last")                                    # noqa: E731
    with np.errstate(invalid="ignore"):
        F = {"Owned under 2 years": mo < 24, "Owned 2 to 5 years": (mo >= 24) & (mo < 60), "Owned 5 to 10 years": (mo >= 60) & (mo < 120), "Owned 10 to 20 years": (mo >= 120) & (mo < 240), "Owned 20 years or more": mo >= 240,
             "Deceased-estate notice in the last 2 years": x("dec_months") <= 23, "Repossession or company entry since bought (2 years)": x("b_since") > 0, "Such an entry in the 2 years before they bought": x("b_before") > 0,
             "Sale certificate, no sale since: 1 to 6 months": x("c_sale") <= 6, "The same: 7 to 24 months": (x("c_sale") > 6) & (x("c_sale") <= 24), "The same: over 2 years": (x("c_sale") > 24) & (x("c_sale") < 300), "Letting certificate since bought": x("c_rent") < 300,
             "Energy rating F or G": x("own_score") <= 38, "Energy rating D or E": (x("own_score") > 38) & (x("own_score") <= 68), "Energy rating A to C": x("own_score") > 68, "Built before 1900": age < 1900, "Built since 2003": age >= 2003,
             "Detached": x("type") == 0, "Semi-detached": x("type") == 1, "Terraced": x("type") == 2, "Flat": x("type") == 3, "Bought new": x("new") > 0, "Worth over 10% less than they paid (area prices moved on)": paid < -.1, "Worth over 10% more": paid > .1,
             "Did better than its area at the sale before": x("own_step") > .15, "Did worse than its area at the sale before": x("own_step") < -.15, "Local prices fell over the last year": x("grow12") < 0, "Local prices rose 8% or more": x("grow12") >= .08,
             "Valued under £150,000": v < np.log(150_000), "Valued £150,000 to £400,000": (v >= np.log(150_000)) & (v < np.log(400_000)), "Valued £400,000 to £1m": (v >= np.log(400_000)) & (v < np.log(1e6)), "Valued over £1m": v >= np.log(1e6),
             "Poorest fifth of areas": x("imd_rank") <= .2, "Richest fifth of areas": x("imd_rank") > .8, "Area with many over 75": (x("age_75_84") + x("age_85_plus")) > 15, "Area with many private renters": x("private_rent") > 35}
    return F


def test(folder):
    R = {"values": json.load(open(SHM / "about.json"))["days"], "resale": resale()}; say("next-sale check"); C = json.load(open(SHM / "about.json"))["cols"]; R["weights"] = json.load(open(SHM / "weights.json"))
    R["weights"].update(json.load(open(SHM / "weights_lean.json")))
    # A: of those who sold, who sold at 10% or more under, and did the gap go by the next sale? Facts on ten years' sellers, rankings on the six tested
    G = {}; T = {}; N = {}; put = lambda n, v: G.setdefault(n, []).append(v)                                                                                # noqa: E731
    for y in range(2015, FULL[-1] + 1):
        Y = LP(y); L = labels(Y); k = np.nonzero(L["sold"])[0]; X = np.load(SHM / f"x_{y}.npy", mmap_mode="r"); F = facts(X, C, Y["v"])
        for n, f in F.items():
            T.setdefault(n, []).append(f[k]); N.setdefault(n, []).append([(f * Y["w"]).sum(), (f & L["sold"]).sum(), Y["w"].sum()])
        for n in ("u10", "u15", "o10"):
            put(n, L[n][k])
        Z = {**np.load(SHM / f"s_{y}.npz"), **np.load(SHM / f"l_{y}.npz")} if y in FULL else None
        for n, v in (("gap", Y["gap"][k]), ("back", Y["back"][k]), ("dist", Y["dist"][k]), ("live", Y["p"][k]), ("year", np.full(len(k), y))):
            put(n, v)
        for n in ("d10", "d10_price", "d10_events", "lean", "lean_price", "lean_events"):
            put(n, Z[n][k] if Z else np.full(len(k), np.nan, "float32"))
    G = {n: np.concatenate(v) for n, v in G.items()}; d = G["dist"]; g = np.clip(G["gap"], FLOOR_, -FLOOR_).astype("float64"); again = np.isfinite(G["back"]) & (np.abs(G["back"]) < 1.6) & (G["gap"] > FLOOR_) & (G["gap"] < -FLOOR_); bk = np.where(again, G["back"], 0).astype("float64"); every = np.ones(len(d), bool); late = G["year"] >= FULL[0]

    def real(f, of=None):
        """The group's average gap against the other sellers', and how much of that had gone by the next sale."""
        o = (every if of is None else of) & ~f; f = f & (every if of is None else of); a, b = boot(d, f * 1., f * g, o * 1., o * g, (f & again) * 1., (f & again) * g, (f & again) * bk, (o & again) * 1., (o & again) * g, (o & again) * bk); low = lambda m: m[..., 1] / m[..., 0] - m[..., 3] / m[..., 2]; then = lambda m: m[..., 5] / m[..., 4] - m[..., 8] / m[..., 7]; rose = lambda m: m[..., 6] / m[..., 4] - m[..., 9] / m[..., 7]      # noqa: E731
        r = {"gap_against_others": [round(float(low(a)), 4)] + span(low(b)), "sold_again": int(a[4])}
        if a[4] >= 100:
            r.update({"those_gap": [round(float(then(a)), 4)] + span(then(b)), "those_rose": [round(float(rose(a)), 4)] + span(rose(b))})
        return r
    A = {"sellers": int(late.sum()), "under10": share(d, G["u10"], late), "under15": share(d, G["u15"], late), "over10": share(d, G["o10"], late), "facts": {}, "rank": {}, "lean": {}}
    for n in T:
        f = np.concatenate(T[n]); m = np.array(N[n]).sum(0); q = f & late; a, b = boot(d, q * G["u10"], q * np.nan_to_num(G["d10_price"])); A["facts"][n] = {"sellers": int(f.sum()), "of_homes": round(float(m[0] / m[2]), 4), "sells": round(float(m[1] / max(m[0], 1)), 4), "under10": share(d, G["u10"], f), "under15": share(d, G["u15"], f), "over10": share(d, G["o10"], f), "middle_gap": round(float(np.median(g[f])), 4), "against_like": [round(float(a[0] / a[1]), 3)] + span(b[:, 0] / b[:, 1]), **real(f)}
    tops = lambda s, f: np.concatenate([np.zeros((~late).sum(), bool)] + [top(s[G["year"] == y], f, np.ones((G["year"] == y).sum())) for y in FULL])                # noqa: E731
    for n in ("live", "d10_price", "d10_events", "d10"):
        t = tops(G[n], .1); A["rank"][n] = {"auc": round(float(np.mean([auc(G["u10"][G["year"] == y], G[n][G["year"] == y], np.ones((G["year"] == y).sum())) for y in FULL])), 4), "top_tenth": {"under10": share(d, G["u10"], t), "under15": share(d, G["u15"], t), "over10": share(d, G["o10"], t), "middle_gap": round(float(np.median(G["gap"][t])), 4)}}
    for n in ("lean_price", "lean_events", "lean"):
        A["lean"][n] = {"correlation": round(float(np.corrcoef(G[n][late], g[late])[0, 1]), 4)}
        for w, f in (("lowest 1%", .01), ("lowest 5%", .05), ("lowest tenth", .1)):
            t = tops(-G[n], f); A["lean"][n][w] = {"sellers": int(t.sum()), "said": round(float(G[n][t].mean()), 4), "under10": share(d, G["u10"], t), "over10": share(d, G["o10"], t), "middle_gap": round(float(np.median(g[t])), 4), **real(t, late)}
    R["A"] = A; say("sellers")
    # B: of every owned home, who sells in time and at 10% or more under
    names = ["live", "sell", "u10", "u15", "u10_price", "u10_events", "product", "saving", "notice"]; H = {}; B = {}; years = {}
    for y in FULL:
        Y, Z = LP(y), {**np.load(SHM / f"s_{y}.npz"), **np.load(SHM / f"l_{y}.npz")}; L, E = labels(Y), labels(Y, 1, 12); had = np.load(SHM / f"x_{y}.npy", mmap_mode="r")[:, C.index("dec_months")] <= 23; b = (Y["ahead_b"] >= 7) & (Y["ahead_b"] <= 18) & (Y["gap_b"] > FLOOR_) & (Y["gap_b"] <= CUT10); s = {"live": Y["p"], "product": Z["sell"] * Z["d10"], "saving": Z["sell"] * np.maximum(-Z["lean"], 0), "notice": np.where(had, 1, 0) + Z["sell"] * Z["d10"], **{n: Z[n] for n in names[1:6]}}; d, wt = Y["dist"], Y["w"]
        hits = {"sold": L["sold"], "u10": L["u10"], "u15": L["u15"], "o10": L["o10"], "sold12": E["sold"], "u10_12": E["u10"], "u15_12": E["u15"], "u10_or_b": L["u10"] | b}; g = np.where(L["sold"], np.nan_to_num(np.clip(Y["gap"], FLOOR_, -FLOOR_)), 0); again = L["u10"] & np.isfinite(Y["back"]) & (np.abs(Y["back"]) < 1.6); zero = L["sold"] & (np.abs(Y["gap"]) < .025) & np.isfinite(Y["back"]) & (np.abs(Y["back"]) < 1.6)
        cols = [np.ones(len(d))] + [h.astype("float32") for h in hits.values()] + [g, again.astype("float32"), np.where(again, Y["gap"], 0), np.where(again, Y["back"], 0), zero.astype("float32"), np.where(zero, Y["back"], 0), Z["u10"], (Y["type"] == 3) * 1., had * 1.]; add = lambda key, t: H.setdefault(key, []).append(np.column_stack([np.bincount(d[t], weights=(c * wt)[t], minlength=4000) for c in cols]))      # noqa: E731
        add(("all", "all"), np.ones(len(d), bool))
        for n in names:
            for w, t in (("top 1%", top(s[n], .01, wt)), ("top tenth", top(s[n], .1, wt)), ("top tenth of each district", top(s[n], .1, wt, d))):
                add((n, w), t)
        house = Y["type"] != 3; add(("all", "houses"), house)
        for n in ("live", "sell", "u10", "saving"):
            for a, f in (("top 1% of houses", .01), ("top tenth of houses", .1)):
                t = np.zeros(len(d), bool); i = np.nonzero(house)[0]; t[i] = top(s[n][i], f, wt[i]); add((n, a), t)
        add(("notice", "notice alone"), had); add(("live", "notice alone"), top(s["live"], float((had * wt).sum() / wt.sum()), wt)); add(("saving", "notice alone"), top(s["saving"], float((had * wt).sum() / wt.sum()), wt))
        years[y] = {n: {w: round(float(np.average(L["u10"][top(s[n], f, wt)], weights=wt[top(s[n], f, wt)]) / np.average(L["u10"], weights=wt)), 2) for w, f in (("top 1%", .01), ("top tenth", .1))} for n in ("live", "u10")}; say(y, years[y])
        t1, t2 = top(s["live"], .01, wt), top(s["u10"], .01, wt); years[y]["overlap_top1"] = round(float(wt[t1 & t2].sum() / wt[t1].sum()), 3)
        if y == 2019:
            R["side"] = {n: {"auc": round(auc(L["u10"], Z[n], wt), 4), **{w: share(d, L["u10"], top(Z[n], f, wt), wt) for w, f in (("top 1%", .01), ("top tenth", .1))}} for n in ("u10_events", "u10_side")}; k = np.nonzero(L["sold"])[0]; X = np.load(SHM / f"x_{y}.npy", mmap_mode="r"); x = lambda n: X[k][:, C.index(n)].astype("float32")      # noqa: E731
            R["side"]["facts"] = {n: {"sellers": int(f.sum()), "under10": share(d[k], L["u10"][k], f), "expected": round(float(Z["d10_price"][k][f].mean()), 4)} for n, f in (("Bankruptcy notice in the last 4 years", x("bk_months") <= 47), ("Planning application since bought (10 years)", x("plan_n") > 0), ("Refused in the last 3 years", x("plan_refused") > 0), ("Extension applied for", x("plan_extension") > 0))}
    hk = ["homes", *hits, "gap", "again", "again_gap", "again_back", "zero", "zero_back", "said", "flat", "notice"]; W = np.random.default_rng(11).poisson(1, (BOOT, 4000)); S = {k: sum(v) for k, v in H.items()}; z = {k: (v.sum(0), W @ v) for k, v in S.items()}; base = z[("all", "all")]; c = {n: i for i, n in enumerate(hk)}
    rate = lambda k, a, b="homes": [round(float(z[k][0][c[a]] / max(z[k][0][c[b]], 1)), 4)] + span(z[k][1][:, c[a]] / np.maximum(z[k][1][:, c[b]], 1))                       # noqa: E731
    for k in z:
        v, q = z[k]; r = {a: rate(k, a) for a in hits}; r["of_sellers_under10"] = rate(k, "u10", "sold"); r["of_sellers_over10"] = rate(k, "o10", "sold"); r["sellers_mean_gap"] = rate(k, "gap", "sold"); r["resold"] = int(v[c["again"]])
        for a in ("sold", "u10", "u15", "u10_12", "u15_12", "u10_or_b", "sold12"):
            f = lambda m, n: (m[..., c[a]] / m[..., 0]) / (n[..., c[a]] / n[..., 0]); r["lift_" + a] = [round(float(f(v, base[0])), 3)] + span(f(q, base[1]))               # noqa: E731
            if k[0] not in ("all", "live"):
                l = z[("live", k[1])]; r["against_live_" + a] = [round(float(f(v, l[0])), 3)] + span(f(q, l[1]))                                                              # noqa: E741
        r["said"], r["flats"], r["notices"] = (round(float(v[c[a]] / v[0]), 4) for a in ("said", "flat", "notice"))
        if v[c["again"]] >= 100:                                             # of the discount in the hits, the share gone by the next sale, against homes that sold at our value
            f = lambda m, n: (m[..., c["again_back"]] / m[..., c["again"]] - n[..., c["zero_back"]] / n[..., c["zero"]]) / -(m[..., c["again_gap"]] / m[..., c["again"]]); r["regained"] = [round(float(f(v, base[0])), 3)] + span(f(q, base[1]))      # noqa: E731
        B.setdefault(k[1], {})[k[0]] = r
    R["B"], R["years"] = B, years; json.dump(R, open(OUT / "UNDER_VALUE.json", "w"), indent=1); say("written")


def report():
    R = json.load(open(OUT / "UNDER_VALUE.json")); A, B, Q = R["A"], R["B"], R["resale"]; pc = lambda v, n=1: f"{100 * v:.{n}f}%"; rng = lambda v, n=1: f"{100 * v[0]:.{n}f}% ({100 * v[1]:.{n}f} to {100 * v[2]:.{n}f})"; x = lambda v: f"{v[0]:.2f} ({v[1]:.2f} to {v[2]:.2f})"      # noqa: E731
    half = lambda v: f"{100 * v[0]:.0f}% ({100 * v[1]:.0f} to {100 * v[2]:.0f})"; V = [v for y, v in R["values"].items() if int(y) >= FULL[0]]; one = lambda v: f"1 in {1 / v[0]:.0f}"                                                                                       # noqa: E731
    t, l, base, n = B["top 1%"]["u10"], B["top 1%"]["live"], B["all"]["all"], B["notice alone"]["notice"]
    SHOW = ("Deceased-estate notice in the last 2 years", "Letting certificate since bought", "Worth over 10% less than they paid (area prices moved on)", "Area with many private renters", "Terraced", "Poorest fifth of areas", "Owned 20 years or more", "Flat", "Area with many over 75", "Owned 2 to 5 years", "Sale certificate, no sale since: 1 to 6 months", "The same: 7 to 24 months", "Repossession or company entry since bought (2 years)", "Local prices fell over the last year", "Energy rating F or G", "Detached", "Valued over £1m")
    md = ["# Owners likely to sell soon and for less than market value", "",
          f"**Partly.** Of the best 1% of homes in a ranking built for it, {pc(t['u10'][0])} sell 6 to 18 months on at 10% or more under our value ({one(t['u10'])}). Of the live sale score's best 1%, {pc(l['u10'][0], 2)} do ({one(l['u10'])}); of all homes, {pc(base['u10'][0], 2)} ({one(base['u10'])}).",
          f"But only about {100 * t['regained'][0]:.0f}% of the discount in those hits had gone by the next sale: most of it is our own estimate being too high. The one fact that clearly marks low sellers is a deceased-estate notice.", "",
          "**Good enough for the site?** Not as a label or a filter: 39 of its best 40 homes would not do what the label says, and most of the discount is our error. It would serve as a private sort when choosing whom to write to. That is Claude's view, for the user to decide.", "",
          f"Tested on 1 October of 2019 to 2024, a tenth of all homes, never used to fit the sale model. Each year is scored by models taught on years at least two before. Ranges are 95%, by resampling whole postcode districts. The value is made as the site's is, from sales before that day only, moved to the month of sale with local prices: it misses by {pc(min(v['typical_miss'] for v in V))} to {pc(max(v['typical_miss'] for v in V))} in the middle case.", "",
          "## How much of a gap under our value is real?", "", f"Homes sold 2010 to 2026 and then sold again ({Q['sold_again']:,}). A real discount, or a tired home since done up, is gained back by the next sale, against homes that had sold at our value. An error in our value is not.", "",
          "| First sale | Homes sold again | Average gap | Gained back by the next sale |", "|---|---|---|---|"]
    md += [f"| {k} our value | {v['homes']:,} | {100 * np.expm1(v['gap']):+.0f}% | {half(v['regained'])} |" for k, v in Q["bands"].items()]
    md += ["", f"So about half of an under-value gap is real or was put right. Over-value gaps, where there is no bargain to undo, shrink by {100 * Q['all_over10']['regained'][0]:.0f}%, which is the size of plain noise.", "", "| Time to the next sale | 10% or more under: gained back | 10% or more over: lost |", "|---|---|---|"]
    md += [f"| {k} | {half(v['under']['regained'])} | {half(v['over']['regained'])} |" for k, v in Q["when"].items()]
    md += ["", f"Improvement is mixed in and cannot be taken out: homes back on sale within a year gained most, as a home bought to do up would. Where two certificates show no change in size or energy score, the gain was still {half(Q['certificate']['no change']['regained'])} on {Q['certificate']['no change']['homes']} homes, but a new kitchen leaves no trace there.", "",
           "## Of those who sell, who sells low?", "", f"Of {A['sellers']:,} sellers, {pc(A['under10'][0])} sold at 10% or more under our value, {pc(A['under15'][0])} at 15% or more under, and {pc(A['over10'][0])} at 10% or more over. Most facts that raise the first raise the last as well: they mark homes that are hard to value, not owners who sell low. The average gap against other sellers is the fairer guide.", "",
           "| Known on the day | Sellers, 2015 to 2024 | 10%+ under | 10%+ over | Average gap against other sellers | 10%+ under, against like homes |", "|---|---|---|---|---|---|"]
    md += [f"| {k} | {v['sellers']:,} | {pc(v['under10'][0])} | {pc(v['over10'][0])} | {100 * v['gap_against_others'][0]:+.1f}% ({100 * v['gap_against_others'][1]:+.1f} to {100 * v['gap_against_others'][2]:+.1f}) | {x(v['against_like'])} |" for k, v in A["facts"].items() if k in SHOW]
    e = A["facts"]["Deceased-estate notice in the last 2 years"]; w = A["lean"]["lean"]; S = R["side"]["facts"]
    md += ["", "\"Against like homes\" compares with what a model using only value, type, size and sale history expected (1 is as expected), 2019 to 2024. The other facts tried are in the JSON.", "",
           f"- **Deceased-estate notices:** {pc(e['under10'][0])} sold at 10% or more under, {pc(e['over10'][0])} at 10% or more over. Of these, {e['sold_again']} sold again, and had gained {100 * e['those_rose'][0]:.1f}% ({100 * e['those_rose'][1]:.1f} to {100 * e['those_rose'][2]:.1f}) on other homes by then, as much as they had been under. The notice files have a gap in 2020 and 2021.",
           f"- **All facts together** say a little about who sells low on average (correlation {w['correlation']:.2f}). The tenth of sellers said to be lowest sold {100 * -w['lowest tenth']['gap_against_others'][0]:.1f}% lower than the rest, the lowest 1% {100 * -w['lowest 1%']['gap_against_others'][0]:.1f}% lower. Both had gained it back by the next sale, so this part is real or repairable.",
           f"- **On 2019 alone** (the data ends there): bankruptcy notices {pc(S['Bankruptcy notice in the last 4 years']['under10'][0])} against {pc(S['Bankruptcy notice in the last 4 years']['expected'])} expected, {S['Bankruptcy notice in the last 4 years']['sellers']} sellers, so nothing seen. Homes with a planning application since they were bought: {pc(S['Planning application since bought (10 years)']['under10'][0])} against {pc(S['Planning application since bought (10 years)']['expected'])}: our value misses the work done. That data is for research only.",
           "- Repossessions and sales to companies are not in the sale records the score uses. Counting them as sales too changes no conclusion (`u10_or_b` in the JSON).", "",
           "## Of all owners, who sells soon and low?", "", "Sale completing 6 to 18 months after the day, as the live score. \"Live\" is the live sale model before its small extra step for notices; \"Sale chance, refitted\" is a sale score with all the facts here, notices included.", "",
           "| Group | Ranked by | Sell at all | Sell 10%+ under | Against live | Sell 15%+ under | Against live | Of those who sell: 10%+ under / over | Their average gap | Of the hits' discount, gained back |", "|---|---|---|---|---|---|---|---|---|---|"]
    for g in ("top 1%", "top tenth", "top tenth of each district", "top 1% of houses"):
        for k, name in (("live", "Live"), ("sell", "Sale chance, refitted"), ("u10", "**Sells 10%+ under**"), ("saving", "Sale chance x average discount")):
            r = B[g][k]; md.append(f"| {g[0].upper() + g[1:]} | {name} | {pc(r['sold'][0])} | {rng(r['u10'], 2)} | {x(r['against_live_u10']) if k != 'live' else '1'} | {pc(r['u15'][0], 2)} | {x(r['against_live_u15']) if k != 'live' else '1'} | {100 * r['of_sellers_under10'][0]:.0f}% / {100 * r['of_sellers_over10'][0]:.0f}% | {100 * r['sellers_mean_gap'][0]:+.1f}% | {half(r['regained']) if 'regained' in r else 'too few'} |")
    md += [f"| All homes | | {pc(base['sold'][0])} | {rng(base['u10'], 2)} | | {pc(base['u15'][0], 2)} | | {100 * base['of_sellers_under10'][0]:.0f}% / {100 * base['of_sellers_over10'][0]:.0f}% | {100 * base['sellers_mean_gap'][0]:+.1f}% | {half(base['regained'])} |", f"| Homes with a notice ({pc(base['notices'], 2)} of all) | | {pc(n['sold'][0])} | {rng(n['u10'], 2)} | {x(n['against_live_u10'])} | {pc(n['u15'][0], 2)} | {x(n['against_live_u15'])} | {100 * n['of_sellers_under10'][0]:.0f}% / {100 * n['of_sellers_over10'][0]:.0f}% | {100 * n['sellers_mean_gap'][0]:+.1f}% | too few |", "",
           "For homes with a notice, \"against live\" compares with the same number of homes from the top of the live score.", "",
           f"- **Within 12 months of the day**, homes already on the market included: {pc(t['u10_12'][0])} of the new ranking's best 1% against {pc(l['u10_12'][0])} of the live one's ({x(t['against_live_u10_12'])} times).", "- **Year by year**, best 1% against live: " + ", ".join(f"{y} {v['u10']['top 1%'] / v['live']['top 1%']:.1f}" for y, v in R["years"].items()) + " times.",
           f"- **The chance it gives is right:** it said {pc(t['said'], 2)} for its best 1% and {pc(t['u10'][0], 2)} did.", f"- **Flats** are {100 * t['flats']:.0f}% of its best 1% and {100 * base['flats']:.0f}% of homes. Among houses alone the gain over live is much the same.",
           f"- Part of the gain is only fresher teaching: a refitted sale score already finds {x(B['top 1%']['sell']['against_live_u10'])} times the live one's hits in the best 1%.", "",
           "## What it is worth, and what the cards assume", "",
           f"Of those who sell, the best 1% go for {100 * -t['sellers_mean_gap'][0]:.1f}% under our value on average, against {100 * l['sellers_mean_gap'][0]:+.1f}% for the live score's best 1%. The {100 * t['of_sellers_under10'][0]:.0f}% who sell 10% or more under do so by about a fifth, and about a third of that is real or repairable: some 6 to 7% of the price. Homes with a notice go for {100 * -n['sellers_mean_gap'][0]:.1f}% under.", "",
           "The offer curve (`offer_curve.py`) assumes an owner is about half as likely to sell at 10% under our price as at it: 3.6% becomes 1.9% for the average home, and 1.4% at 15% under. That slope is a judgement. These records cannot test it: they show what owners got on the open market, not the least they would have taken from a card. No card quotes a price below our estimate today.", "",
           "## Rules that bear on it", "", "A business that buys from consumers must follow the unfair trading rules of the Digital Markets, Competition and Consumers Act 2024, and land counts as a product: what it tells an owner about value must not mislead ([CMA guidance](https://www.gov.uk/government/publications/unfair-commercial-practices-cma207/unfair-commercial-practices)). On Claude's reading, a card that offers less than our own estimate could not call that figure the market value. For scale, owners who sold to quick-sale firms typically gave up 10 to 25% of market value ([OFT, 2013](https://assets.publishing.service.gov.uk/media/555de48540f0b669c400014b/oft1499.pdf)).", "",
           "## Proven, and not", "", "- **Proven:** the ranking beats the sale score at finding sales under our value, in every year and for houses alone; its chances are right; notices mark homes that sell low, and that part is gained back later.", "- **Not proven:** that any owner accepted less than they could have got. Condition is unseen, so a low price for a tired home and a bargain look the same. Nothing here covers owners who were never on the sale record, or a direct offer.",
           "- **Left out:** ethnicity and religion of an area (kept out of every model). Certificates are tied to a home only for purchases since 2008.", "- **A note on the run:** values for 2009 to 2021 were made for the whole country at once, 2022 to 2024 in two halves to save memory. 2021 made again the second way gave the same picture (16.7% of sellers at 10% or more under, against 16.8%).", "", "Code: `research/src/under_value.py`. Every figure: `UNDER_VALUE.json`."]
    (OUT / "UNDER_VALUE.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    {"catb": catb, "build": build, "score": score, "lean": lean, "test": test, "report": report}[sys.argv[1]](*sys.argv[2:])
