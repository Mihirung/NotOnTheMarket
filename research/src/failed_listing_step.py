"""The step that puts unused sale certificates into the live score.

For a home whose property we know, with a sale certificate lodged 12 to 120 months ago since the owner moved in and no sale after it,
a small model learns what to add to the live model's log-odds. Every other home keeps its score exactly. Homes with a certificate less
than a year old are left alone too: most are probably on the market now, and the score is for homes that are not.

    python failed_listing_step.py <folder>        the folder failed_listing.py wrote; tests, then fits the step on every year

    Step(day).add(keys, first_step, tenure)       what it adds, for the live score (export_site_v5.py); day is year * 12 + month - 1

It reads home_place.parquet as the last refresh left it: a purchase since then cannot have an unused certificate a year old.

The test: fitted only on years whose outcome was known on the day, then the best tenth of each postcode district with and without it.
Writes outputs/signals/FAILED_LISTING_STEP.json, outputs/lab/model_failed_listing.txt and lab_failed_listing.json. PYTHONPATH=research/src.
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from micro_test import logit

LAB, OUT = Path("research/outputs/lab"), Path("research/outputs/signals"); COLS = ["first_step", "tenure", "sale_cert_age", "sale_cert_n", "sale_cert_first"]; LOW, HIGH = 12, 120; ROUNDS = 150
PAR = dict(objective="binary", learning_rate=.05, num_leaves=8, min_data_in_leaf=1000, lambda_l2=10., verbose=-1, num_threads=4, seed=1, monotone_constraints=[1, 0, 0, 0, 0])


def fit(X, y, base):
    """What to add to the first step's log-odds, starting from its own figure."""
    return lgb.train(PAR, lgb.Dataset(X, y, init_score=base, feature_name=COLS), ROUNDS)


def main(D):
    d = pd.read_parquet(f"{D}/rows.parquet", columns=["w", "age", "n", "first", "own", "ok", "Y", "district", "model_deploy_late"]); d = d[d.w >= 6].reset_index(drop=True)      # a sale inside six months was already under way
    y = (d.w < 18).to_numpy(); Y = d.Y.to_numpy(); lg = logit(d.model_deploy_late.to_numpy(float)); has = (d.ok & d.age.between(LOW, HIGH)).to_numpy(); fresh = (d.ok & (d.age < LOW)).to_numpy(); X = np.column_stack([lg, d.own, d.age, d.n, d["first"]]).astype("float32")
    base = lg.copy()                                                                     # each year's own level, from homes without the signal, so the step learns the signal and not the market
    for t in np.unique(Y):
        m = (Y == t) & ~has & ~fresh; r, p = y[m].mean(), 1 / (1 + np.exp(-lg[m])); base[Y == t] = lg[Y == t] + np.log(r / p.mean())
    test = np.isin(Y, [2023, 2024, 2025]); new, lev = lg.copy(), base.copy()
    for t in (2023, 2024, 2025):
        tr, te = has & (Y <= t - 2), has & (Y == t); a = fit(X[tr], y[tr], base[tr]).predict(X[te], raw_score=True); new[te] += a; lev[te] += a
    k = test & ~fresh; g = pd.factorize(d.district + d.Y.astype(str))[0]; ds, names = pd.factorize(d.district); nd = len(names); tie = 1e-9 * np.random.default_rng(0).random(len(d)); draw = np.random.default_rng(3).poisson(1., (500, nd)).astype(float); L, B = {}, {}
    n0, y0 = np.bincount(ds[k], minlength=nd).astype(float), np.bincount(ds[k], y[k], nd)
    for c, v in (("live", lg), ("with_step", new)):
        h = np.zeros(len(d), bool); h[k] = pd.Series((v + tie)[k]).groupby(g[k]).rank(pct=True, ascending=False).to_numpy() <= .1; a, b = np.bincount(ds[h], y[h], nd), np.bincount(ds[h], minlength=nd).astype(float); L[c] = round(float(a.sum() / b.sum() / (y0.sum() / n0.sum())), 3); B[c] = (draw @ a) / (draw @ b) / ((draw @ y0) / (draw @ n0)); L[c + "_share_with_certificate"] = round(float(has[h].mean()), 4)
    s = lambda v: 1 / (1 + np.exp(-v)); gain = [round(L["with_step"] - L["live"], 3), *[round(float(v), 3) for v in np.percentile(B["with_step"] - B["live"], [2.5, 97.5])]]; cal = {}                                  # noqa: E731
    for a, b in ((12, 18), (18, 24), (24, 36), (36, 60), (60, 121)):
        m = test & has & d.age.between(a, b - 1).to_numpy(); cal[f"{a} to {b - 1} months"] = {"home_years": int(m.sum()), "sold": round(float(y[m].mean()), 4), "live_said": round(float(s(base[m]).mean()), 4), "step_said": round(float(s(lev[m]).mean()), 4)}
    m = test & has; q = pd.qcut(s(lev[m]), 10, duplicates="drop"); tens = pd.DataFrame({"said": s(lev[m]), "sold": y[m], "q": q}).groupby("q", observed=True)[["said", "sold"]].mean().round(4).to_numpy().tolist()
    rep = {"what": "sales completing 6 to 18 months after 1 January 2023, 2024 and 2025; fitted on years two or more before; homes with a sale certificate under a year old left out", "home_years": int(k.sum()), "with_certificate": int((k & has).sum()), "lift": L, "gain": gain, "by_age": cal, "said_and_sold_in_tenths": tens, "passes": bool(gain[1] > 0)}
    print(json.dumps(rep, indent=1)); json.dump(rep, open(OUT / "FAILED_LISTING_STEP.json", "w"), indent=1); b = fit(X[has], y[has], base[has]); b.save_model(str(LAB / "model_failed_listing.txt"))
    json.dump({"columns": COLS, "months": [LOW, HIGH], "after_purchase": 6, "file": "model_failed_listing.txt", "rows": int(has.sum()), "passes": rep["passes"], "gain": gain, "score": "log-odds = the live model's log-odds + the step's raw output, for homes with an unused sale certificate this old"}, open(LAB / "lab_failed_listing.json", "w"), indent=1)


class Step:
    """What to add to the live score's log-odds on a scoring day. Homes whose property is not known, or without such a certificate, get 0."""
    def __init__(self, day, tx="research/data/live/transactions.parquet"):
        import glob
        import pyarrow.parquet as pq
        import home_place as HP
        self.spec = json.load(open(LAB / "lab_failed_listing.json")); assert self.spec["passes"] and self.spec["columns"] == COLS; self.day, (self.low, self.high) = day, self.spec["months"]; C = []
        for f in sorted(glob.glob("research/data/epc/certificates_*.parquet")):
            if int(f[-12:-8]) * 12 + 11 < day - self.high:
                continue
            c = pq.read_table(f, columns=["uprn", "lodged", "transaction"]).to_pandas(); c = c[c.transaction.astype(str).str.lower().isin(["marketed sale", "non marketed sale"]).to_numpy()]; u, d = pd.to_numeric(c.uprn, errors="coerce"), pd.to_datetime(c.lodged, errors="coerce"); ok = u.notna() & d.notna(); C.append(pd.DataFrame({"u": u[ok].astype("int64"), "m": (d.dt.year * 12 + d.dt.month - 1)[ok].astype("int32")}))
        C = pd.concat(C).drop_duplicates(); C = C[C.m < day]; cut = {int(k): v["cut"] for k, v in json.load(open(HP.REPORT))["shared_out"]["kinds"].items()}
        h = pd.read_parquet(HP.CACHE / "home_place.parquet", columns=["key", "uprn", "p", "kind"]); off = pd.read_parquet("research/data/uprn/official.parquet").drop_duplicates("key").set_index("key").uprn; o = off.reindex(h.key).fillna(-1).to_numpy("int64"); u = np.where(o >= 0, o, np.where(h.p.to_numpy() >= h.kind.map(cut).to_numpy(), h.uprn.to_numpy("int64"), -1))
        h = pd.DataFrame({"key": h.key.to_numpy(), "u": u, "o": o >= 0})[u >= 0]; h = h[h.o | ~h.u.duplicated(keep=False)]; h = h[h.u.isin(C.u.unique())]; C = C[C.u.isin(h.u)]                    # one property cannot be two homes
        t = pq.read_table(tx, columns=["key", "year", "month"]); k = t["key"].to_numpy(); i = np.isin(k, h.key.to_numpy()); b = pd.Series((t["year"].to_numpy()[i].astype("int32") * 12 + t["month"].to_numpy()[i].astype("int32") - 1)).groupby(k[i]).max(); del t, k
        m = h.merge(C, on="u"); m["b"] = b.reindex(m.key).to_numpy(); m = m[m.m >= m.b + self.spec["after_purchase"]].sort_values(["key", "m"]); m["r"] = m.groupby("key").cumcount(ascending=False); m = m[m.r < 6]; g = m.groupby("key").m.agg(["max", "min", "size"])
        self.C = pd.DataFrame({"age": day - g["max"], "n": g["size"], "first": day - g["min"]}); self.C = self.C[self.C.age.between(self.low, self.high)]; self.model = lgb.Booster(model_file=str(LAB / self.spec["file"])); self.used = 0

    def add(self, keys, first_step, tenure):
        i = self.C.index.get_indexer(keys); on = np.flatnonzero(i >= 0); out = np.zeros(len(keys))
        if len(on):
            c = self.C.iloc[i[on]]; out[on] = self.model.predict(np.column_stack([first_step[on], tenure[on], c.age, c.n, c["first"]]).astype("float32"), raw_score=True, num_threads=4); self.used += len(on)
        return out


if __name__ == "__main__":
    main(sys.argv[1])
