"""The test for failed_listing.py: what became of homes with a sale certificate and no sale, and does it find more sellers?"""
import glob
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from failed_listing import BANDS, BOOT, EDGES, OUT, PAR, before, sales, say
from micro_test import logit

KIND = {"marketed sale": 0, "non marketed sale": 0, "rental (private)": 1, "rental": 1, "new dwelling": 3}


def certificates():
    C = []
    for f in sorted(glob.glob("research/data/epc/certificates_*.parquet")):
        c = pq.read_table(f, columns=["uprn", "lodged", "transaction"]).to_pandas(); u = pd.to_numeric(c.uprn, errors="coerce"); d = pd.to_datetime(c.lodged, errors="coerce"); ok = u.notna() & d.notna(); C.append(pd.DataFrame({"u": u[ok].astype("int64"), "m": (d.dt.year * 12 + d.dt.month - 1)[ok].astype("int32"), "k": c.transaction[ok].astype(str).str.lower().map(KIND).fillna(2).astype("int8")}))
    return pd.concat(C).drop_duplicates().sort_values(["u", "m"])


def age(u, bought, day, C, wait):
    """Months since the latest certificate lodged `wait` months or more after the purchase, how many there are, and months since the first."""
    k, v = C.u.to_numpy(), C.m.to_numpy(); i, q, _ = before(u, k, v, day); lo = i - q + 1; last = np.where(q > 0, v[np.minimum(np.maximum(i, 0), len(v) - 1)], -1); ok = (q > 0) & (last >= bought + wait)
    n = np.zeros(len(u)); first = np.full(len(u), np.nan)
    for s in range(6):                                                                   # the last six are plenty
        j = i - s; g = ok & (j >= lo); m = np.where(g, v[np.maximum(j, 0)], -1); g &= m >= bought + wait; n += g; first = np.where(g, day - m, first)
    return np.where(ok, day - last, np.nan), n, first


def gather(D):
    """One line for each home and year: what became of it, the live model's figures and its certificates as known on the day."""
    k, ym, _ = sales(); C = certificates(); S, R = C[C.k == 0], C[C.k == 1]; L = []; say("read")
    for f in sorted(glob.glob(f"{D}/then_*.parquet")):
        Y = int(f[-12:-8]); day = Y * 12; d = pd.read_parquet(f).merge(pd.read_parquet(f"{D}/score_{Y}.parquet"), on="key").drop_duplicates("key"); key = d.key.to_numpy(); i, q, hi = before(key, k, ym, day); d["w"] = np.where(i + 1 < hi, ym[np.minimum(i + 1, len(ym) - 1)] - day, 10 ** 6)
        b, u = d.bought.to_numpy(), np.where(d.ok, d.uprn, -1); d["age"], d["n"], d["first"] = age(u, b, day, S, 6); d["rent"] = age(u, b, day, R, 1)[0]; d["own"] = (day - b) / 12; d["Y"] = Y; d["district"] = d.district.astype(str); L.append(d.drop(columns=["uprn", "pc"])); say(Y, len(d))
    pd.concat(L, ignore_index=True).to_parquet(f"{D}/rows.parquet")


def main(D, off="no"):
    """off = "yes": leave out every home with a sale certificate less than a year old, which is probably on the market already."""
    if not Path(f"{D}/rows.parquet").exists():
        gather(D)
    D = pd.read_parquet(f"{D}/rows.parquet"); D = D[~(D.age < 12)].reset_index(drop=True) if off == "yes" else D; D["band"] = np.where(D.age.isna(), 0, np.digitize(D.age.fillna(0), EDGES[1:-1]) + 1); D.loc[D.age > 120, "band"] = 0; w = D.w.to_numpy(); six, year, late, early = w < 6, w < 12, (w >= 6) & (w < 18), w < 6; ds = pd.factorize(D.district)[0]; nd = ds.max() + 1; draw = np.random.default_rng(3).poisson(1., (BOOT, nd)).astype(float)
    g = pd.factorize(D.district + D.Y.astype(str))[0]; lg, lg2 = logit(D.model_deploy_late.to_numpy(float)), logit(D.model_deploy.to_numpy(float)); tie = 1e-9 * np.random.default_rng(0).random(len(D)); top = lambda v: pd.Series(v + tie).groupby(g).rank(pct=True, ascending=False).to_numpy() <= .1                 # noqa: E731
    lv = np.empty(len(D))                                                                # the model's figure at each year's own level
    for Y in D.Y.unique():
        m = ((D.Y == Y) & ~early).to_numpy(); lv[(D.Y == Y).to_numpy()] = D.model_deploy_late.to_numpy()[(D.Y == Y).to_numpy()] * late[m].mean() / D.model_deploy_late.to_numpy()[m].mean()
    base = top(lg); rg = lambda a, b: [round(float(v), 4) for v in np.percentile((draw @ a) / np.maximum(draw @ b, 1e-9), [2.5, 97.5])]; ok = D.ok.to_numpy(); rep = {"homes": int(D.key.nunique()), "home_years": len(D), "placed": round(float(ok.mean()), 4), "average": {"six": round(float(six.mean()), 4), "year": round(float(year.mean()), 4), "late": round(float(late[~early].mean()), 4)}, "bands": {}}       # noqa: E731
    for j, t in enumerate(BANDS):
        if not (D.band == j).any():
            continue
        m = ok & (D.band == j).to_numpy(); s = m & ~early; c = lambda v, m: np.bincount(ds[m], v[m].astype(float), nd); one = np.ones(len(D))                    # noqa: E731
        rep["bands"][t] = {"home_years": int(m.sum()), "six": [round(float(six[m].mean()), 4), *rg(c(six, m), c(one, m))], "year": [round(float(year[m].mean()), 4), *rg(c(year, m), c(one, m))], "late": [round(float(late[s].mean()), 4), *rg(c(late, s), c(one, s))], "model": round(float(lv[s].mean()), 4), "top": round(float(base[m].mean()), 3)}; print(t, rep["bands"][t], flush=True)
    m = ok & (D.band >= 5).to_numpy() & (D.age < 36).to_numpy(); rep["twice"] = {str(a): [int((m & x).sum()), round(float(year[m & x].mean()), 4)] for a, x in (("one certificate", (D.n == 1).to_numpy()), ("two or more", (D.n >= 2).to_numpy()))}; print(rep["twice"], flush=True)
    own = D.own.to_numpy(); ctl = np.column_stack([lg, lg2, own]).astype("float32"); cert = np.column_stack([ctl, D.age, D.n, D["first"], D.rent, ok]).astype("float32"); fold = np.random.default_rng(5).permutation(nd)[ds] % 5; Ys = D.Y.to_numpy(); rep["ranking"] = {}

    def step(Z, y, use, tr, te):
        p0 = float(y[tr & use].mean()); b = lg + np.log(p0 / (1 - p0)) - float(np.average(lg[tr & use])); m = lgb.train(PAR, lgb.Dataset(Z[tr & use], y[tr & use], init_score=b[tr & use]), 200); return b[te] + m.predict(Z[te], raw_score=True)
    for name, y, use in (("completes within 6 months", six, np.ones(len(D), bool)), ("completes within 12 months", year, np.ones(len(D), bool)), ("completes 6 to 18 months on", late, ~early)):
        V = {"live": lg.copy(), "control": np.empty(len(D)), "certificates": np.empty(len(D))}; out = {}
        for c, Z in (("control", ctl), ("certificates", cert)):
            for f in range(5):
                V[c][fold == f] = step(Z, y, use, fold != f, fold == f)
        W = {c: top(v) for c, v in V.items()}; n1, y1 = np.bincount(ds[use], minlength=nd).astype(float), np.bincount(ds[use], y[use], nd); B = {}
        for c, h in W.items():
            a, b = np.bincount(ds[use], (y & h)[use], nd), np.bincount(ds[use], h[use].astype(float), nd); out[c] = round(float(a.sum() / b.sum() / (y1.sum() / n1.sum())), 3); B[c] = (draw @ a) / (draw @ b) / ((draw @ y1) / (draw @ n1))
        out["gain"] = [round(out["certificates"] - out["control"], 3), *[round(float(v), 3) for v in np.percentile(B["certificates"] - B["control"], [2.5, 97.5])]]
        F = np.isin(Ys, [2023, 2024, 2025]); fw = {}                                     # fitted only on years already known on the day
        for c, Z in (("control", ctl), ("certificates", cert)):
            v = lg.copy()
            for T in (2023, 2024, 2025):
                v[Ys == T] = step(Z, y, use, Ys <= T - 2, Ys == T)
            h = top(v); fw[c] = h; e = F & use; fw[c + "_lift"] = round(float(y[e & h].mean() / y[e].mean()), 3)
        e = F & use; fw_live = round(float(y[e & W["live"]].mean() / y[e].mean()), 3); q = [(draw @ np.bincount(ds[e], (y & fw[c])[e], nd)) / (draw @ np.bincount(ds[e], fw[c][e].astype(float), nd)) / ((draw @ np.bincount(ds[e], y[e], nd)) / (draw @ np.bincount(ds[e], minlength=nd))) for c in ("control", "certificates")]
        out["years_ahead"] = {"live": fw_live, "control": fw["control_lift"], "certificates": fw["certificates_lift"], "gain": [round(fw["certificates_lift"] - fw["control_lift"], 3), *[round(float(v), 3) for v in np.percentile(q[1] - q[0], [2.5, 97.5])]]}; rep["ranking"][name] = out; say(name, json.dumps(out))
    json.dump(rep, open(OUT / f"FAILED_LISTING{'_OFF' if off == 'yes' else ''}.json", "w"), indent=1)
