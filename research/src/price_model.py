"""What each home would sell for: a predicted price with a likely range, for the homes map.

The rough figure used until now (est_value) moves the last price paid with the median of the whole outcode. This starts from
the last price moved with a repeat-sales index (the same homes sold twice, by postcode area, houses and flats apart), then
learns from what homes went on to sell for how far to correct it: what the home fetched at earlier sales, what has sold
nearby since, how its street has done against the area, floor areas, how long ago it was bought.

Each prediction is made as of a cut-off month from what was known then, for a sale completing 6 to 18 months later, as the
sale chance is. The figure is at the cut-off's prices: nobody knows what the market will do, so no growth is assumed.
The range is set so that eight sales in ten fall inside it.

    python research/src/price_model.py floors     floor areas and building ages from the energy certificates: site5_cache/floor.parquet
    python research/src/price_model.py owners     which certificate is which home's (match_asof.py's match): site5_cache/own_floor.parquet
    python research/src/price_model.py test       fits on earlier cut-offs, tests on sales of May 2025 to April 2026
    python research/src/price_model.py fit        fits on the latest cut-offs: outputs/lab/model_price_{mid,low,high}.txt
    python research/src/price_model.py price      prices every owned home, after home_uprn.py: site5_cache/price.parquet, one row a home
                                                  in scored_all.parquet's order (home-level, so git ignores it), and est_value there

The test writes outputs/lab/price.json; the findings are in outputs/lab/PRICE.md.
"""
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

TX, CACHE, LAB = "research/data/live/transactions.parquet", Path("research/outputs/site5_cache"), Path("research/outputs/lab")
Y0 = 1995; AHEAD = (6, 18)
Q = {"mid": .5, "low": .1, "high": .9}
PAR = dict(learning_rate=.06, num_leaves=63, min_data_in_leaf=300, feature_fraction=.8, bagging_fraction=.7, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=4, seed=7)
FEATS = ["last", "log_paid", "months", "new", "lease", "type", "lat", "lon", "n_sales", "earlier", "own_step", "gap", "pct_mean", "pct_n", "pc_mean", "pc_n", "sect_mean", "sect_n", "dist_mean",
         "pc_step", "pc_step_n", "sec_step", "sec_step_n", "dist_step", "nox", "dense", "km_town", "km_major"]
FLOOR = ["pct_m2", "pct_m2_spread", "pct_age", "pct_certs", "own_m2", "own_rel", "own_sure", "own_grown", "own_age", "own_score"]
AGE = {"before 1900": 1880, "1900-1929": 1915, "1930-1949": 1940, "1950-1966": 1958, "1967-1975": 1971, "1976-1982": 1979, "1983-1990": 1987, "1991-1995": 1993, "1996-2002": 1999, "2003-2006": 2005,
       "2007-2011": 2009, "2007 onwards": 2010, "2012-2021": 2017, "2012 onwards": 2018, "2022 onwards": 2023}


def month(y, m):
    return (y - Y0) * 12 + m - 1


class Sales:
    def __init__(self):
        d = pd.read_parquet(TX, columns=["key", "year", "month", "price", "ptype", "is_new", "leasehold", "postcode"]); self.key = d.key.to_numpy()
        self.m = month(d.year.to_numpy("int32"), d.month.to_numpy("int32")).astype("int32"); self.lp = np.log(d.price.to_numpy("float64")).astype("float32")
        self.type = d.ptype.map({"D": 0, "S": 1, "T": 2, "F": 3}).astype("int8").to_numpy(); self.new, self.lease = d.is_new.to_numpy(), d.leasehold.to_numpy()
        self.pc = d.postcode.cat.codes.to_numpy("int32"); self.names = d.postcode.cat.categories.astype(str); del d
        s = pd.Series(self.names); self.pc_sec, sec = pd.factorize(s.str[:-2]); self.pc_dist, dist = pd.factorize(s.str.split(" ").str[0]); self.pc_area, area = pd.factorize(s.str.extract(r"^([A-Z]+)")[0])
        self.n_sec, self.n_dist, self.n_area = len(sec), len(dist), len(area); self.same = np.r_[False, self.key[1:] == self.key[:-1]]
        assert (np.diff(self.m)[self.same[1:]] >= 0).all(), "a home's sales are not in order"
        G = pd.read_parquet("research/data/geo_postcode.parquet", columns=["postcode", "lat", "lon", "nox", "pc_within_1km", "km_town", "km_major"]).drop_duplicates("postcode").set_index("postcode").reindex(self.names)
        self.geo = {c: G[c].to_numpy("float32") for c in G}
        self.grp = (self.pc_area[self.pc] * 2 + (self.type == 3)).astype("int32")

    def index(self, T):
        """Log price level by month, area and houses or flats, from homes sold twice by month T. Zero at T."""
        i = np.nonzero(self.same & (self.m <= T))[0]; a, b = self.m[i - 1], self.m[i]; d = (self.lp[i] - self.lp[i - 1]).astype("float64")
        k = (b - a >= 6) & (np.abs(d) < 1.6); i, a, b, d = i[k], a[k], b[k], d[k]; w = 1 / (1 + .015 * (b - a)); n = T + 1; g = self.grp[i]

        def solve(A, r, lam, centre):
            D = np.diff(np.eye(n), axis=0); P = lam * D.T @ D; P[n - 1, n - 1] += 1e6
            M = np.zeros((n + 1, n + 1)); M[:n, :n] = P + A[0]; M[:n, n] = M[n, :n] = A[1]; M[n, n] = A[2] + 1e-6
            return np.linalg.solve(M, np.r_[r[0], r[1]])[:n]

        def normal(a, b, w, d):
            A = -np.bincount(a * n + b, weights=w, minlength=n * n).reshape(n, n); A = A + A.T; one = np.bincount(b, weights=w, minlength=n) - np.bincount(a, weights=w, minlength=n)
            A[np.arange(n), np.arange(n)] += np.bincount(b, weights=w, minlength=n) + np.bincount(a, weights=w, minlength=n)
            return (A, one, w.sum()), (np.bincount(b, weights=w * d, minlength=n) - np.bincount(a, weights=w * d, minlength=n), (w * d).sum())

        out = np.zeros((self.n_area * 2, n)); nat = {}
        for f in (0, 1):
            m = (g & 1) == f; nat[f] = solve(*normal(a[m], b[m], w[m], d[m]), 30, None)
        o = np.argsort(g, kind="stable"); s = np.searchsorted(g[o], np.arange(self.n_area * 2 + 1))
        for q in range(self.n_area * 2):
            j = o[s[q]:s[q + 1]]; N = nat[q & 1]; out[q] = N
            if len(j) > 200:
                out[q] = N + solve(*normal(a[j], b[j], w[j], d[j] - N[b[j]] + N[a[j]]), 150, None)
        return (out - out[:, -1:]).astype("float32")

    def features(self, T, I, rows):
        """What was known at month T about the homes last sold at `rows`."""
        past = self.m <= T; v = np.where(past, self.lp - I[self.grp, np.minimum(self.m, T)], np.nan).astype("float64")                       # every sale so far, at T's prices
        step = np.where(past & self.same, v - np.r_[0, v[:-1]], np.nan); step[np.abs(step) > 1.6] = np.nan                                    # did better or worse than the area since the sale before
        first = np.maximum.accumulate(np.where(self.same, 0, np.arange(len(v)))); F = {}
        cv = np.r_[0, np.cumsum(np.where(past, v, 0))]; f0 = first[rows]; n = rows - f0 + 1; F["last"] = v[rows]; F["n_sales"] = n
        with np.errstate(invalid="ignore", divide="ignore"):
            F["earlier"] = np.where(n > 1, (cv[rows] - cv[f0]) / (n - 1) - v[rows], np.nan)
        F["own_step"] = step[rows]; F["gap"] = np.where(n > 1, self.m[rows] - self.m[np.maximum(rows - 1, 0)], np.nan)
        F["log_paid"], F["months"], F["new"], F["lease"], F["type"] = self.lp[rows], T - self.m[rows], self.new[rows], self.lease[rows], self.type[rows]
        pc, ty = self.pc[rows], self.type[rows].astype("int64"); sec, dist = self.pc_sec[pc], self.pc_dist[pc]

        def means(val, back, code, size, mine=None):
            k = np.nonzero(past & (self.m > T - back) & np.isfinite(val))[0]; c = code[k]; s, m = np.bincount(c, weights=val[k], minlength=size), np.bincount(c, minlength=size).astype(float); at = code[rows]; s, m = s[at], m[at]
            if mine is not None:                                                     # the home's own last sale is not a neighbour's
                own = (self.m[rows] > T - back) & np.isfinite(val[rows]); s, m = s - np.where(own, np.nan_to_num(val[rows]), 0), m - own
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(m > .5, s / m, np.nan), m
        P, t = len(self.names), self.type.astype("int64"); full = self.pc.astype("int64")
        a, F["pct_n"] = means(v, 72, full * 4 + t, P * 4, 1); F["pct_mean"] = a - F["last"]; a, F["pc_n"] = means(v, 72, full, P, 1); F["pc_mean"] = a - F["last"]
        a, F["sect_n"] = means(v, 36, self.pc_sec[self.pc].astype("int64") * 4 + t, self.n_sec * 4); F["sect_mean"] = a - F["last"]; a, _ = means(v, 24, self.pc_dist[self.pc].astype("int64") * 4 + t, self.n_dist * 4); F["dist_mean"] = a - F["last"]
        F["pc_step"], F["pc_step_n"] = means(step, 72, full, P, 1); F["sec_step"], F["sec_step_n"] = means(step, 30, self.pc_sec[self.pc].astype("int64"), self.n_sec); F["dist_step"], _ = means(step, 18, self.pc_dist[self.pc].astype("int64"), self.n_dist)
        for a, b in (("lat", "lat"), ("lon", "lon"), ("nox", "nox"), ("dense", "pc_within_1km"), ("km_town", "km_town"), ("km_major", "km_major")):
            F[a] = self.geo[b][pc]
        F = {c: np.asarray(F[c], "float32") for c in FEATS}
        if self.floor is not None:
            F.update(self.sizes(T, rows))
        return pd.DataFrame(F)

    floor = None

    def load_floors(self):
        """Certificates in postcode-and-type order, and each sale's own property where the match gives one."""
        f = pd.read_parquet(CACHE / "floor.parquet"); code = pd.Index(self.names).get_indexer(f.postcode.cat.categories)[f.postcode.cat.codes]; f = f.assign(g=code.astype("int64") * 4 + f.kind)[code >= 0].drop(columns=["postcode", "kind"])
        self.floor = f; w = pd.read_parquet(CACHE / "own_floor.parquet"); k = np.searchsorted(self.key, w.key.to_numpy(), "left"); self.own_u, self.own_p = np.full(len(self.key), -1, "int64"), np.zeros(len(self.key), "float32")
        here = np.zeros(len(w), bool); at = k.copy()
        for _ in range(12):                                                         # the sale of that home in that month
            ok = ~here & (at < len(self.key)); ok[ok] = self.key[at[ok]] == w.key.to_numpy()[ok]; hit = ok.copy(); hit[ok] = self.m[at[ok]] == w.m.to_numpy()[ok]
            self.own_u[at[hit]], self.own_p[at[hit]] = w.u.to_numpy()[hit], w.p.to_numpy()[hit]; here |= hit; at = at + 1
        print(f"certificates placed {len(f):,}; sales with a likely property {here.sum():,} of {len(w):,}", flush=True)

    def sizes(self, T, rows):
        f = self.floor[self.floor.m.to_numpy() <= T].drop_duplicates("uprn", keep="last"); g = self.pc[rows].astype("int64") * 4 + self.type[rows]; q = f.groupby("g"); a = q.area.quantile([.2, .5, .8]).unstack(); n = q.size(); age = q.age.median(); F = {}
        a = a.reindex(g); F["pct_m2"], F["pct_m2_spread"], F["pct_age"], F["pct_certs"] = a[.5].to_numpy(), (a[.8] - a[.2]).to_numpy(), age.reindex(g).to_numpy(), n.reindex(g).fillna(0).to_numpy()
        # the surest match among the home's sales so far
        first = np.maximum.accumulate(np.where(self.same, 0, np.arange(len(self.key)))); best, u = np.zeros(len(rows), "float32"), np.full(len(rows), -1, "int64"); at = rows.copy(); live = np.ones(len(rows), bool)
        while live.any():
            better = live & (self.own_p[at] > best); best[better], u[better] = self.own_p[at[better]], self.own_u[at[better]]; live &= at > first[rows]; at = np.where(live, at - 1, at)
        o = f.set_index("uprn")[["area", "age", "score"]].reindex(u); e = self.floor.drop_duplicates("uprn", keep="first").set_index("uprn").area.reindex(u).to_numpy()
        F["own_m2"], F["own_age"], F["own_score"], F["own_sure"] = o.area.to_numpy(), o.age.to_numpy(), o.score.to_numpy(), np.where(np.isfinite(o.area.to_numpy()), best, 0); F["own_rel"], F["own_grown"] = F["own_m2"] - F["pct_m2"], F["own_m2"] - e
        return {c: np.asarray(F[c], "float32") for c in FLOOR}

    def cohort(self, T):
        """Homes owned at T that sold 6 to 18 months later: their last sale's row, the later sale's row, the features and the truth."""
        i = np.nonzero(self.same & (self.m >= T + AHEAD[0]) & (self.m < T + AHEAD[1]))[0]; i = i[(self.m[i - 1] <= T)]; r = i - 1; I = self.index(T); X = self.features(T, I, r)
        J = self.index(min(T + AHEAD[1] - 1, int(self.m.max()))); g = self.grp[i]; drift = J[g, self.m[i]] - J[g, T]
        return r, i, X, self.lp[i].astype("float64"), drift.astype("float64")


def floors():
    """Floor areas and build ages, by property. Only floor area, rooms, build age, score and the property number are read."""
    import glob
    u = pd.read_parquet("research/data/onsud/uprn_postcode.parquet"); u = u.sort_values("uprn"); uu, up = u.uprn.to_numpy(), u.postcode.cat.codes.to_numpy(); names = u.postcode.cat.categories; del u; parts = []
    form = {"Detached": 0, "Semi-Detached": 1, "Mid-Terrace": 2, "End-Terrace": 2, "Enclosed Mid-Terrace": 2, "Enclosed End-Terrace": 2}
    for f in sorted(glob.glob("research/data/epc/certificates_*.parquet")):
        t = pd.read_parquet(f, columns=["uprn", "lodged", "ptype", "form", "age", "area", "score"]); k = np.where(t.ptype.isin(["Flat", "Maisonette"]), 3, t.form.map(form).fillna(-1)).astype("int8")
        a = t.age.astype(str).str.replace("England and Wales: ", ""); a = a.map({v: AGE.get(v, float(v) if v.isdigit() and 1700 < int(v) < 2030 else np.nan) for v in a.unique()}); i = np.minimum(np.searchsorted(uu, t.uprn.to_numpy()), len(uu) - 1)
        ok = (uu[i] == t.uprn.to_numpy()) & (k >= 0) & t.area.between(15, 1500).to_numpy(); parts.append(pd.DataFrame({"uprn": t.uprn, "m": month(t.lodged.dt.year, t.lodged.dt.month), "area": np.log(t.area.where(t.area > 0)), "age": a, "score": t.score, "kind": k, "pc": up[i]})[ok].astype(
            {"m": "int16", "area": "float32", "age": "float32", "score": "float32", "pc": "int32"}))
    d = pd.concat(parts, ignore_index=True).sort_values(["uprn", "m"], kind="stable", ignore_index=True); d["postcode"] = pd.Categorical.from_codes(d.pop("pc"), names); d.to_parquet(CACHE / "floor.parquet", index=False); print(f"{len(d):,} certificates", flush=True)


def owners():
    """Each purchase's likely property and how sure the match is, from what was known at the time (match_asof.py). Its own process: the two halves do not fit in memory together."""
    import epc_signals as ES, home_uprn as HU, panel2 as P2                                                                  # noqa: E401
    from match_asof import COL, best
    when = json.load(open(CACHE / "live.json")); P2.set_last_year(when["year"] - 1); panel = P2.Panel(TX, shift=when["shift"], late={int(k): v for k, v in when["late"].items()}, fill_new=bool(when.get("fill_new")), verbose=False)
    E = ES.Epc(panel, panel.month); m = HU.Match(panel, E, ahead=0); model = lgb.Booster(model_file=str(LAB / "match_asof.txt")); rows = np.nonzero((E.ym >= E.began) & (panel.ptype >= 0))[0]; out = []
    for a in range(0, len(rows), 500_000):
        r = rows[a:a + 500_000]; D = m.pairs(r); b = best(D[["i", "u"]], model.predict(D[COL].astype("float32"), num_threads=4)); b = b[b.p >= .25]; i = r[b.i.to_numpy()]
        out.append(pd.DataFrame({"key": panel.key[i], "m": E.ym[i] - when["shift"] - Y0 * 12, "u": b.u.to_numpy(), "p": b.p.to_numpy("float32")})); print(f"{a + len(r):,} of {len(rows):,}", flush=True)
    pd.concat(out, ignore_index=True).sort_values(["key", "m"], ignore_index=True).to_parquet(CACHE / "own_floor.parquet", index=False)


def fit(parts, names=Q, rounds=500, cols=None):
    X = pd.concat([p[2] for p in parts], ignore_index=True)[cols or FEATS + FLOOR]; y = np.concatenate([p[3] - p[4] - p[2]["last"].to_numpy() for p in parts]); k = np.abs(y) < 1.6; ds = lgb.Dataset(X[k], y[k], free_raw_data=False)
    return {n: lgb.train({**PAR, "objective": "quantile", "alpha": Q[n]}, ds, rounds) for n in names}


def rough(S, T, r):
    """Today's figure, as it would have been at T: the last price moved with the outcode's yearly median."""
    y, d = S.m // 12, S.pc_dist[S.pc].astype("int64"); past = S.m <= T; yT = (T - 11) / 12; med = pd.Series(S.lp[past]).groupby(d[past] * 100 + np.floor(((S.m[past] - (T + 1)) / 12)).astype("int64") + 60).median()
    k = np.floor((S.m[r] - (T + 1)) / 12).astype("int64") + 60; return S.lp[r] + med.reindex(d[r] * 100 + 59).to_numpy() - med.reindex(d[r] * 100 + k).to_numpy()


def score(err):
    a = np.abs(np.expm1(err)); return {"typical_error": round(float(np.median(a)), 4), "within_10": round(float((a <= .1).mean()), 4), "within_20": round(float((a <= .2).mean()), 4), "lean": round(float(np.median(err)), 4)}


def test():
    t0 = time.time(); S = Sales(); S.load_floors(); print("read", round(time.time() - t0), "s", flush=True); parts = []
    for y in (2020, 2021, 2022):
        parts.append(S.cohort(month(y, 10))); print(y, len(parts[-1][0]), round(time.time() - t0), "s", flush=True)
    T = month(2024, 10); r, i, X, lp, drift = S.cohort(T); L = X["last"].to_numpy("float64"); print("test year read", round(time.time() - t0), "s", flush=True)
    plain = L + fit(parts, ["mid"], cols=FEATS)["mid"].predict(X[FEATS]); M = fit(parts); print("fitted", round(time.time() - t0), "s", flush=True); P = {n: L + m.predict(X[m.feature_name()]) for n, m in M.items()}
    R = {"homes": len(r), "as_of": "2024-10", "sold": "2025-04 to 2026-03", "market_moved": round(float(np.median(drift)), 4)}
    for n, p in (("rough", rough(S, T, r)), ("index", L), ("no_floors", plain), ("model", P["mid"])):
        ok = np.isfinite(p); R[n] = {**score((p - lp)[ok]), "at_same_prices": score((p - lp + drift)[ok])}
    z = np.where(lp < P["mid"], (lp - P["mid"]) / np.minimum(P["low"] - P["mid"], -.01), (lp - P["mid"]) / np.maximum(P["high"] - P["mid"], .01)); R["inside_before"] = round(float((z <= 1).mean()), 4); wide = R["widen"] = round(float(np.quantile(z, .8)), 3)
    P["low"], P["high"] = P["mid"] + np.minimum(P["low"] - P["mid"], -.01) * wide, P["mid"] + np.maximum(P["high"] - P["mid"], .01) * wide; inside = (lp >= P["low"]) & (lp <= P["high"]); R["inside_range"] = round(float(inside.mean()), 4); R["range_width"] = [round(float(np.median(np.exp(P[n] - P["mid"]))), 3) for n in ("low", "high")]
    ty = S.type[r]; own = X["months"].to_numpy() / 12; pr = np.exp(P["mid"])
    cut = lambda k: {"homes": int(k.sum()), "rough": score((rough_ - lp)[k & np.isfinite(rough_)])["typical_error"], **score((P["mid"] - lp)[k]), "inside": round(float(inside[k].mean()), 3)}; rough_ = rough(S, T, r)      # noqa: E731
    R["by_type"] = {n: cut(ty == q) for q, n in enumerate(("Detached", "Semi-detached", "Terraced", "Flat"))}; R["by_owned"] = {n: cut((own >= a) & (own < b)) for n, a, b in (("Under 5 years", 0, 5), ("5 to 9", 5, 10), ("10 to 19", 10, 20), ("20 or more", 20, 99))}
    R["by_price"] = {n: cut((pr >= a) & (pr < b)) for n, a, b in (("Under £200k", 0, 2e5), ("£200k to £500k", 2e5, 5e5), ("£500k to £1m", 5e5, 1e6), ("Over £1m", 1e6, 1e12))}
    R["page"] = {"typical": R["model"]["typical_error"], "within_10": R["model"]["within_10"], "within_20": R["model"]["within_20"], "rough": R["rough"]["typical_error"], "homes": len(r)}
    imp = pd.Series(M["mid"].feature_importance("gain"), M["mid"].feature_name()); R["weights"] = (imp / imp.sum()).round(3).sort_values(ascending=False).head(14).to_dict(); json.dump(R, open(LAB / "price.json", "w"), indent=1); print(json.dumps(R, indent=1), round(time.time() - t0), "s")


def report():
    R = json.load(open(LAB / "price.json")); pc = lambda v: f"{100 * v:.1f}%"                                                                          # noqa: E731
    row = lambda n, r: f"| {n} | {pc(r['typical_error'])} | {pc(r['within_10'])} | {pc(r['within_20'])} | {100 * r['lean']:+.1f}% |"                 # noqa: E731
    out = ["# What each home would sell for", "", f"Prices predicted as of October 2024 for the {R['homes']:,} homes that then sold between April 2025 and March 2026, against what they fetched. The model was fitted on three",
           "earlier cut-offs (October 2020, 2021 and 2022) and saw none of these sales. No market growth is assumed: prices moved "f"{100 * R['market_moved']:+.1f}% between the cut-off and the sales.", "",
           "| Prediction | Typical miss | Within 10% | Within 20% | Lean |", "|---|---|---|---|---|", row("Last price moved with the outcode's median (used until December 2026)", R["rough"]), row("Last price moved with a repeat-sales index", R["index"]),
           row("Model without floor areas", R["no_floors"]), row("**Model (deployed)**", R["model"]), "", f"The likely range holds {pc(R['inside_range'])} of the sales, after widening the fitted range {R['widen']} times (it held {pc(R['inside_before'])} before). It runs from "
           f"{100 * (R['range_width'][0] - 1):.0f}% to +{100 * (R['range_width'][1] - 1):.0f}% around the prediction for the middle home.", ""]
    for t, k in (("Type", "by_type"), ("Owned for", "by_owned"), ("Predicted price", "by_price")):
        out += [f"| {t} | Homes | Rough figure's typical miss | Model's typical miss | Within 10% | Within 20% | In the likely range |", "|---|---|---|---|---|---|---|"] + [f"| {n} | {r['homes']:,} | {pc(r['rough'])} | {pc(r['typical_error'])} | {pc(r['within_10'])} | {pc(r['within_20'])} | {pc(r['inside'])} |" for n, r in R[k].items()] + [""]
    out += ["What the model leans on most: " + ", ".join(f"{n} {pc(v)}" for n, v in list(R["weights"].items())[:10]) + ".", "", "**Limits.** Only homes that sold can be tested, and those that sell soon after buying have often been improved. The model cannot see condition or most extensions. Sales of the last few",
            "months are still being registered, so the newest prices rest on fewer sales."]
    (LAB / "PRICE.md").write_text("\n".join(out) + "\n"); print("\n".join(out))


def refit():
    t0 = time.time(); S = Sales(); S.load_floors(); end = int(S.m.max()); parts = []
    for back in (42, 30, 18):                                                       # the last of these saw sales up to the latest month
        T = end - back; parts.append(S.cohort(T)); print(f"cut-off {T // 12 + Y0}-{T % 12 + 1:02d}: {len(parts[-1][0]):,} later sales, {time.time() - t0:.0f} s", flush=True)
    for n, m in fit(parts).items():
        m.save_model(str(LAB / f"model_price_{n}.txt"))
    print(f"fitted {time.time() - t0:.0f} s")


def price():
    t0 = time.time(); S = Sales(); S.load_floors(); T = int(S.m.max()); I = S.index(T); M = {n: lgb.Booster(model_file=str(LAB / f"model_price_{n}.txt")) for n in Q}; wide = json.load(open(LAB / "price.json"))["widen"]
    key = pd.read_parquet(CACHE / "home_uprn.parquet", columns=["key"]).key.to_numpy(); s = pd.read_parquet(CACHE / "scored_all.parquet"); assert len(s) == len(key), "run home_uprn.py again: the scores have changed"
    r = np.maximum(np.searchsorted(S.key, key, "right") - 1, 0); ok = (S.key[r] == key) & ~s.unseen.to_numpy()                                    # each home's latest sale
    paid = np.round(np.exp(S.lp[r].astype("float64"))); assert np.mean(np.abs(paid[ok] / s.price.to_numpy()[ok] - 1) < .001) > .99, "the last prices do not match the scored homes"
    P = {n: np.full(len(s), np.nan) for n in Q}; at = np.nonzero(ok)[0]
    for a in range(0, len(at), 4_000_000):
        i = at[a:a + 4_000_000]; X = S.features(T, I, r[i]); L = X["last"].to_numpy("float64")
        for n, m in M.items():
            P[n][i] = L + m.predict(X[m.feature_name()], num_threads=4)
        print(f"{a + len(i):,} of {len(at):,}, {time.time() - t0:.0f} s", flush=True)
    rough_ = s.get("est_rough", s.est_value).to_numpy("float64"); mid = np.clip(np.where(ok, np.exp(P["mid"]), rough_), 10_000, 60_000_000); lo, hi = np.minimum(P["low"] - P["mid"], -.01) * wide, np.maximum(P["high"] - P["mid"], .01) * wide
    D = pd.DataFrame({"key": key, "price": mid.astype("float32"), "below": np.clip(np.nan_to_num(np.round(100 * (1 - np.exp(lo))), nan=25), 1, 90).astype("uint8"), "above": np.clip(np.nan_to_num(np.round(100 * np.expm1(hi)), nan=35), 1, 250).astype("uint8")})
    D.to_parquet(CACHE / "price.parquet", index=False); s["est_rough"], s["est_value"] = rough_.astype("float32"), D.price.to_numpy(); s.to_parquet(CACHE / "scored_all.new.parquet", index=False); (CACHE / "scored_all.new.parquet").replace(CACHE / "scored_all.parquet")
    q = np.log(mid[ok] / rough_[ok]); print(f"priced {ok.mean():.2%} of {len(s):,} homes at {T // 12 + Y0}-{T % 12 + 1:02d} prices; median £{np.median(mid):,.0f}, rough £{np.median(rough_):,.0f}; more than a fifth from the rough figure {np.mean(np.abs(q) > .2):.1%}; range -{D.below.median():.0f}% +{D.above.median():.0f}%; {time.time() - t0:.0f} s")
    assert ok.mean() > .98 and .8 < np.median(mid) / np.median(rough_) < 1.25, "the prices look wrong"


if __name__ == "__main__":
    {"test": test, "floors": floors, "owners": owners, "fit": refit, "price": price, "report": report}[sys.argv[1]]()
