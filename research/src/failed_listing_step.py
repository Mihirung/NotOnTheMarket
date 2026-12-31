"""The step that puts unused sale certificates into the live score.

For a home with a sale certificate lodged 12 to 120 months ago since the owner moved in, and no sale after it, a small model learns what
to add to the live model's log-odds. It also reads how sure we are which property the home is, how many homes that property might be, and
whether a letting or another certificate came later. Every other home keeps its score exactly. Homes with a certificate less than a year
old are left alone too: most are probably on the market now, and the score is for homes that are not.

    python failed_listing_step.py <folder>        the folder failed_listing.py wrote; tests, then fits the step on every year

    Step(day).add(keys, first_step, tenure)       what it adds, for the live score (export_site_v5.py); day is year * 12 + month - 1

It reads home_place.parquet as the last refresh left it: a purchase since then cannot have an unused certificate a year old.

The test: fitted only on years whose outcome was known on the day, then the best tenth of each postcode district with and without it.
Writes outputs/signals/FAILED_LISTING_STEP.json, outputs/lab/model_failed_listing.txt and lab_failed_listing.json. PYTHONPATH=research/src.
"""
import glob
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from micro_test import logit

LAB, OUT = Path("research/outputs/lab"), Path("research/outputs/signals"); COLS = ["first_step", "tenure", "sale_cert_age", "sale_cert_n", "sale_cert_first", "match_p", "match_shared", "rent_cert_age", "other_cert_age"]; LOW, HIGH = 12, 120; ROUNDS = 150
PAR = dict(objective="binary", learning_rate=.05, num_leaves=8, min_data_in_leaf=1000, lambda_l2=10., verbose=-1, num_threads=4, seed=1, monotone_constraints=[1] + [0] * (len(COLS) - 1))


def fit(X, y, base):
    """What to add to the first step's log-odds, starting from its own figure."""
    return lgb.train(PAR, lgb.Dataset(X, y, init_score=base, feature_name=COLS), ROUNDS)


def gather(D):
    """One line for each home and year, with the certificates of its likeliest property as known on the day, however sure the match is."""
    from failed_listing import before, sales
    from failed_listing_test import age, certificates
    k, ym, _ = sales(); C = certificates(); L = []
    for f in sorted(glob.glob(f"{D}/then_*.parquet")):
        Y = int(f[-12:-8]); day = Y * 12; d = pd.read_parquet(f).merge(pd.read_parquet(f"{D}/score_{Y}.parquet"), on="key").drop_duplicates("key"); key = d.key.to_numpy(); i, _, hi = before(key, k, ym, day); d["w"] = np.where(i + 1 < hi, ym[np.minimum(i + 1, len(ym) - 1)] - day, 10 ** 6).astype("int32"); b, u = d.bought.to_numpy(), d.uprn.to_numpy()
        d["age"], d["n"], d["first"] = age(u, b, day, C[C.k == 0], 6); d["rent"], d["other"] = age(u, b, day, C[C.k == 1], 1)[0], age(u, b, day, C[C.k == 2], 6)[0]; d["own"] = (day - b) / 12; d["Y"] = Y; d["share"] = d.groupby("uprn").uprn.transform("size").clip(upper=200); L.append(d[["key", "p", "ok", "w", "age", "n", "first", "rent", "other", "own", "Y", "share", "district", "model_deploy_late"]].astype({"district": str, **{c: "float32" for c in ("age", "n", "first", "rent", "other", "own")}}))
    pd.concat(L, ignore_index=True).to_parquet(f"{D}/soft.parquet", index=False)


def main(D):
    if not Path(f"{D}/soft.parquet").exists():
        gather(D)
    d = pd.read_parquet(f"{D}/soft.parquet"); d["district"] = d.district.astype(str); d = d[d.w >= 6].reset_index(drop=True)      # a sale inside six months was already under way
    y = (d.w < 18).to_numpy(); Y = d.Y.to_numpy(); lg = logit(d.model_deploy_late.to_numpy(float)); has = d.age.between(LOW, HIGH).to_numpy(); fresh = (d.ok & (d.age < LOW)).to_numpy(); X = np.column_stack([lg, d.own, d.age, d.n, d["first"], d.p, d.share, d.rent, d.other]).astype("float32")
    base = lg.copy()                                                                     # each year's own level, from homes without the signal, so the step learns the signal and not the market
    for t in np.unique(Y):
        m = (Y == t) & d.age.isna().to_numpy(); r, p = y[m].mean(), 1 / (1 + np.exp(-lg[m])); base[Y == t] = lg[Y == t] + np.log(r / p.mean())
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
    """What to add to the live score's log-odds on a scoring day. Homes without such a certificate get 0."""
    def __init__(self, day, tx="research/data/live/transactions.parquet"):
        from concurrent.futures import ProcessPoolExecutor
        self.spec = json.load(open(LAB / "lab_failed_listing.json")); assert self.spec["passes"] and self.spec["columns"] == COLS; self.day, (self.low, self.high) = day, self.spec["months"]
        with ProcessPoolExecutor(1) as p:                                                # in its own process, so that the scoring gets the memory back
            self.C = p.submit(self.find, day, tx).result()
        self.model = lgb.Booster(model_file=str(LAB / self.spec["file"])); self.used = 0

    def save(self, path):
        """For the homes map: the year of the latest such certificate, for homes whose property we are sure of."""
        c = self.C[self.C.sure]; pd.DataFrame({"key": c.index.to_numpy(), "year": ((self.day - c.age.to_numpy()) // 12).astype("int16")}).to_parquet(path, index=False)

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != "model"}

    def find(self, day, tx):
        """Every home with an unused sale certificate this old: months since the latest and the first, and how many."""
        import pyarrow.parquet as pq
        import home_place as HP
        from failed_listing_test import KIND
        C = []
        for f in sorted(glob.glob("research/data/epc/certificates_*.parquet")):
            if int(f[-12:-8]) * 12 + 11 < day - self.high:
                continue
            c = pq.read_table(f, columns=["uprn", "lodged", "transaction"]).to_pandas(); u, d = pd.to_numeric(c.uprn, errors="coerce"), pd.to_datetime(c.lodged, errors="coerce"); ok = u.notna() & d.notna(); C.append(pd.DataFrame({"u": u[ok].astype("int64"), "m": (d.dt.year * 12 + d.dt.month - 1)[ok].astype("int32"), "k": c.transaction[ok].astype(str).str.lower().map(KIND).fillna(2).astype("int8")}))
        C = pd.concat(C).drop_duplicates(); C = C[(C.m < day) & (C.k < 3)]; cut = {int(k): v["cut"] for k, v in json.load(open(HP.REPORT))["shared_out"]["kinds"].items()}
        h = pd.read_parquet(HP.CACHE / "home_place.parquet", columns=["key", "uprn", "p", "kind"]).drop_duplicates("key"); off = pd.read_parquet("research/data/uprn/official.parquet").drop_duplicates("key").set_index("key").uprn; o = off.reindex(h.key).fillna(-1).to_numpy("int64"); known = o >= 0; like = h.uprn.to_numpy("int64"); taken = ~known & np.isin(like, o[known])
        h = pd.DataFrame({"key": h.key.to_numpy(), "u": np.where(known, o, like), "p": np.where(known, 1., h.p.to_numpy()).astype("float32"), "sure": known | (h.p.to_numpy() >= h.kind.map(cut).to_numpy())})[(known | (like >= 0)) & ~taken]                        # one property cannot be two homes: what the register gives one home is no other's
        h["share"] = h.groupby("u").u.transform("size").clip(upper=200).astype("int16"); h = h[h.u.isin(C.u[C.k == 0].unique())]; C = C[C.u.isin(h.u)]
        t = pq.read_table(tx, columns=["key", "year", "month"]); k = t["key"].to_numpy(); i = np.isin(k, h.key.to_numpy()); b = pd.Series((t["year"].to_numpy()[i].astype("int32") * 12 + t["month"].to_numpy()[i].astype("int32") - 1)).groupby(k[i]).max(); del t, k
        m = h[["key", "u"]].merge(C, on="u"); m["b"] = b.reindex(m.key).to_numpy(); m = m[m.m >= m.b + np.where(m.k == 1, 1, self.spec["after_purchase"])]; later = {c: day - m[m.k == j].groupby("key").m.max() for c, j in (("rent", 1), ("other", 2))}; m = m[m.k == 0].sort_values(["key", "m"]); m["r"] = m.groupby("key").cumcount(ascending=False); m = m[m.r < 6]; g = m.groupby("key").m.agg(["max", "min", "size"])
        c = pd.DataFrame({"age": day - g["max"], "n": g["size"], "first": day - g["min"]}); c = c[c.age.between(self.low, self.high)]; i = h.set_index("key").reindex(c.index)
        return c.assign(p=i.p, share=i.share, sure=i.sure.astype(bool), **{k: v.reindex(c.index) for k, v in later.items()})

    def add(self, keys, first_step, tenure):
        i = self.C.index.get_indexer(keys); on = np.flatnonzero(i >= 0); out = np.zeros(len(keys))
        if len(on):
            c = self.C.iloc[i[on]]; out[on] = self.model.predict(np.column_stack([first_step[on], tenure[on], c.age, c.n, c["first"], c.p, c.share, c.rent, c.other]).astype("float32"), raw_score=True, num_threads=4); self.used += len(on)
        return out


if __name__ == "__main__":
    main(sys.argv[1])
