"""Which property (UPRN) each scored home is, and how sure we are.

The sale records name a home by its address and the maps by its UPRN, and no address may be used to join them. So:

  1. The Land Registry's own answer, where it has published one (official_uprn.py).
  2. Otherwise a scored match. A home needs an energy certificate before it is sold, so the candidates are the
     properties of its kind in its postcode with a sale certificate in the run-up to the purchase. A small model
     weighs the evidence for each (how long before the sale, how many others there are, other sales that could explain
     the certificate, whether the price fits the floor area). It learns from the homes in step 1, and only matches
     as sure as the cut-off are kept: those are right nine times in ten on homes it has not seen.

Before this, epc_signals.py's rule (exactly one candidate) was taken as the answer; the official lookup shows it is
right 65% of the time, which is good enough for a ranking signal but not for putting a home on a house.

Writes research/outputs/site5_cache/home_uprn.parquet, row for row with scored_all.parquet: uprn (-1 not known),
how (0 none, 1 official, 2 matched), cert24 (a sale certificate since the home was bought and no sale after it: 1 on
the home itself, 2 one in the postcode that is probably this home's), key (build_dataset.py's property key).

Usage: PYTHONPATH=research/src python research/src/home_uprn.py      (about five minutes; most of the machine's memory)
"""
import glob
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import panel2 as P2
from epc_signals import COLS, Epc

CACHE = Path("research/outputs/site5_cache")
REPORT = Path("research/outputs/lab/home_match.json")
M, RIGHT = 100_000, .90
COL = ["lag", "nd", "certs", "cands", "rank", "known", "uprns", "kind", "new", "sales_between", "sales_after", "same_month", "sales5", "gap2",
       "m2", "rooms", "off", "off_rank", "off_best", "off_signed"]


class Match:
    def __init__(self, p, E, ahead=1):
        self.ahead = ahead                                                                     # months past the purchase in which its certificate may be lodged
        self.g, self.ym, self.new, self.price, self.n_uprn = E.g, E.ym, p.is_new, p.price, E.n_uprn
        k = (E.c_k == 0) | (E.c_k == 3); g, m, u, d = E.c_g[k], E.c_ym[k], E.c_u[k], E.c_k[k] == 3
        o = np.lexsort((m, g)); self.sk, self.su, self.sd, self.sm = g[o] * M + m[o], u[o], d[o], m[o]; del k, g, m, u, d, o
        f = pd.DataFrame({"g": E.c_g, "u": E.c_u, "m": E.c_ym}).groupby(["g", "u"], sort=False).m.min().reset_index()
        self.first = np.sort(f.g.to_numpy("int64") * M + f.m.to_numpy()); del f
        self.sales = np.sort(E.g.astype("int64") * M + E.ym)
        self.dist = pd.factorize(pd.Series(p.pc_names).astype(str).str.rsplit(" ", n=1).str[0])[0]
        a = pd.concat([pd.read_parquet(f, columns=["uprn", "area", "rooms"]).astype({"area": "float32", "rooms": "float32"}) for f in sorted(glob.glob("research/data/epc/certificates_*.parquet"))])
        a = a[a.area.between(15, 1500)].drop_duplicates("uprn", keep="last").sort_values("uprn"); self.au, self.am, self.ar = a.uprn.to_numpy(), a.area.to_numpy(), a.rooms.to_numpy()

    def pairs(self, rows):
        """Every candidate for each purchase, with the evidence for it."""
        g = self.g[rows].astype("int64"); G, Y = g * M, self.ym[rows].astype("int64"); new = self.new[rows]
        lo = np.searchsorted(self.sk, G + Y - np.where(new, 30, 20)); n = np.searchsorted(self.sk, G + Y + 1 + self.ahead) - lo
        i = np.repeat(np.arange(len(rows)), n); j = np.repeat(lo, n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        D = pd.DataFrame({"i": i, "u": self.su[j], "lag": Y[i] - self.sm[j], "nd": self.sd[j]}).sort_values(["i", "u", "lag"])
        certs = D.groupby(["i", "u"], sort=False).size().to_numpy(); D = D.drop_duplicates(["i", "u"]).assign(certs=certs); i = D.i.to_numpy(); lag = D.lag.to_numpy(); q = (G + Y)[i]
        by = D.groupby("i"); D["cands"], D["rank"] = by.u.transform("size"), by.lag.rank(method="min")
        s = D.sort_values(["i", "lag"]); two = s.groupby("i").lag.nth(1); D["gap2"] = D.i.map(pd.Series(two.to_numpy(), index=s.loc[two.index, "i"].to_numpy())).fillna(99) - D.lag
        D["known"] = (np.searchsorted(self.first, G + Y + 1) - np.searchsorted(self.first, G))[i]; D["uprns"] = self.n_uprn[g // 4][i]; D["kind"] = (g % 4)[i]; D["new"] = np.asarray(new)[i]
        at, up = np.searchsorted(self.sales, q), np.searchsorted(self.sales, q + 1); D["sales_between"] = at - np.searchsorted(self.sales, q - lag + 1); D["sales_after"] = np.searchsorted(self.sales, q + 13) - up
        D["same_month"], D["sales5"] = up - at, at - np.searchsorted(self.sales, q - 60)
        k = np.minimum(np.searchsorted(self.au, D.u.to_numpy()), len(self.au) - 1); hit = self.au[k] == D.u.to_numpy(); D["m2"], D["rooms"] = np.where(hit, self.am[k], np.nan), np.where(hit, self.ar[k], np.nan)
        D["r"] = np.log(np.maximum(self.price[rows][i], 1)) - np.log(D.m2); D["off_signed"] = D.r - D.groupby([self.dist[g // 4][i], D.kind.to_numpy(), Y[i] // 24]).r.transform("median")
        D["off"] = D.off_signed.abs(); D["off_rank"] = D.groupby("i").off.rank(method="min"); D["off_best"] = D.off - D.groupby("i").off.transform("min")
        return D


def fit(m, rows, truth):
    """Trained on the official answers; the cut-off is where matches on homes left out of training are right RIGHT of the time."""
    D = m.pairs(rows); D["y"] = D.u.to_numpy() == truth[D.i.to_numpy()]; X = D[COL].astype("float32"); f = D.i.to_numpy() % 5; p = np.zeros(len(D))
    par = dict(objective="binary", learning_rate=.06, num_leaves=31, min_data_in_leaf=200, verbose=-1, num_threads=4)
    for k in range(5):
        p[f == k] = lgb.train(par, lgb.Dataset(X[f != k], D.y[f != k]), 200).predict(X[f == k])
    b = D.assign(p=p).sort_values("p", ascending=False).drop_duplicates("i"); b["right"] = b.y.expanding().mean(); ok = b[b.right >= RIGHT]
    rep = {"homes": len(rows), "with_candidates": int(b.shape[0]), "target": RIGHT, "cut": round(float(ok.p.min()), 4), "share_kept": round(len(ok) / len(rows), 4), "right_at_cut": round(float(ok.y.mean()), 4),
           "by_type": {t: round(float(v), 3) for t, v in ok.groupby("kind").y.mean().items()}}
    return lgb.train(par, lgb.Dataset(X, D.y), 200), rep


def main():
    when = json.load(open(CACHE / "live.json")); year = when["year"]; P2.set_last_year(year - 1)
    panel = P2.Panel("research/data/live/transactions.parquet", shift=when["shift"], late={int(k): v for k, v in when["late"].items()}, fill_new=bool(when.get("fill_new")))
    s = np.nonzero(~panel.sold & (panel.ptype >= 0))[0]
    base = pq.read_table(CACHE / "scored_all.parquet", columns=["price", "p_sale", "unseen"]).to_pandas(); n = int((~base.unseen).sum())
    assert n == len(s) and (base.price.to_numpy()[:n] == panel.price[s]).all(), "not the homes that were scored"
    E = Epc(panel, panel.month); N = len(base); uprn, how, cert, key = np.full(N, -1, "int64"), np.zeros(N, "int8"), np.zeros(N, "int8"), np.zeros(N, "int64"); key[:n] = panel.key[s]
    i12 = COLS.index("pool_share_12m")
    for a in range(0, n, 1_000_000):
        F = E.features(s[a:a + 1_000_000], np.full(min(1_000_000, n - a), year, "int32")); cert[a:a + len(F)] = np.where(np.nan_to_num(F[:, i12]) > .5, 2, 0)
    off = pd.read_parquet("research/data/uprn/official.parquet").set_index("key").uprn; t = off.reindex(key[:n]).fillna(-1).to_numpy("int64"); known = t >= 0
    m = Match(panel, E); model, rep = fit(m, s[known], t[known]); print(json.dumps(rep))
    top = base.p_sale.to_numpy()[:n] >= np.quantile(base.p_sale.to_numpy()[:n], .7)          # only the homes the map can show
    rows = np.nonzero(top & ~known & (panel.year[s] * 12 >= E.began - 12))[0]
    for a in range(0, len(rows), 1_000_000):
        r = rows[a:a + 1_000_000]; D = m.pairs(s[r])
        if len(D):
            D["p"] = model.predict(D[COL].astype("float32"), num_threads=4); D = D[D.p >= rep["cut"]].sort_values("p", ascending=False).drop_duplicates("i"); uprn[r[D.i.to_numpy()]] = D.u.to_numpy(); how[r[D.i.to_numpy()]] = 2
    uprn[:n][known], how[:n][known] = t[known], 1
    twice = pd.Series(uprn).duplicated(keep=False).to_numpy() & (how == 2); uprn[twice], how[twice] = -1, 0      # one property cannot be two homes
    # a sale certificate on the home itself since it was bought
    t0 = year * 12; h = np.nonzero(how[:n] > 0)[0]; k = E.c_k == 0; c = pd.DataFrame({"u": E.c_u[k], "m": E.c_ym[k]}); c = c[(c.m >= t0 - 24) & (c.m < t0) & c.u.isin(uprn[h])].groupby("u").m.max()
    last = c.reindex(uprn[h]).fillna(0).to_numpy(); cert[h] = np.where(last > E.ym[s[h]], 1, 0)
    pd.DataFrame({"uprn": uprn, "how": how, "cert24": cert, "key": key}).to_parquet(CACHE / "home_uprn.parquet", index=False); json.dump(rep, open(REPORT, "w"), indent=1)
    print(f"{n:,} scored homes: official {int((how == 1).sum()):,}, matched {int((how == 2).sum()):,} of {len(rows):,} tried; certificates {np.bincount(cert, minlength=3).tolist()}")


if __name__ == "__main__":
    main()
