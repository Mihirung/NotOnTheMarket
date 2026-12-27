"""Does a better match between homes and certificates improve the score for homes likely to sell and not yet listed?

epc_signals.py takes a certificate as a home's own when it is the only candidate at a purchase. The Land Registry's own
property numbers (official_uprn.py) show that is right 65% of the time. home_uprn.py's learned match is right nine times in
ten, but it was built for the map, and one of its clues (sales in the postcode in the year after the purchase) looks past
the day a home is scored. Here the match is learned again from what was known in the month of the purchase, applied to every
sale since October 2008, and the certificate columns are worked out from it. Three sets of columns are compared:

    old      the only-candidate rule, as deployed
    sure     the learned match where it is right nine times in ten
    likely   the learned match where it is more likely right than not, with how sure it is as one more column

The test is screen_late.py's: a small second step on the deployed model's prediction, aimed at sales that complete between
July of the scoring year and June of the next, fitted on one test year and scored on the other. It decides whether a refit
of the full model is worth its time.

    python research/src/match_asof.py learn      from the live sales: writes outputs/lab/match_asof.txt and .json
    python research/src/match_asof.py apply      to the research table: writes data/panel3/match_asof.npz
    python research/src/match_asof.py columns    writes data/panel3/test_M_<set>.npy for the test homes
    python research/src/match_asof.py test       writes outputs/signals/MATCH_LATE.json and .md
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import epc_signals as ES
import home_uprn as HU
import panel2 as P2

LAB, OUT, PANEL = Path("research/outputs/lab"), Path("research/outputs/signals"), Path("research/data/panel3")
TX = "research/data/transactions.parquet"
COL = [c for c in HU.COL if c != "sales_after"]
PAR = dict(objective="binary", learning_rate=.06, num_leaves=31, min_data_in_leaf=200, verbose=-1, num_threads=4)


def best(D, p):
    return D.assign(p=p).sort_values("p", ascending=False).drop_duplicates("i")


def learn():
    when = json.load(open(HU.CACHE / "live.json")); P2.set_last_year(when["year"] - 1)
    panel = P2.Panel("research/data/live/transactions.parquet", shift=when["shift"], late={int(k): v for k, v in when["late"].items()}, fill_new=bool(when.get("fill_new")))
    s = np.nonzero(~panel.sold & (panel.ptype >= 0))[0]; E = ES.Epc(panel, panel.month)
    t = pd.read_parquet("research/data/uprn/official.parquet").set_index("key").uprn.reindex(panel.key[s]).fillna(-1).to_numpy("int64"); rows, truth = s[t >= 0], t[t >= 0]
    m = HU.Match(panel, E, ahead=0); D = m.pairs(rows); D["y"] = D.u.to_numpy() == truth[D.i.to_numpy()]; X = D[COL].astype("float32"); f = D.i.to_numpy() % 5; p = np.zeros(len(D))
    for k in range(5):
        p[f == k] = lgb.train(PAR, lgb.Dataset(X[f != k], D.y[f != k]), 200).predict(X[f == k])
    b = best(D, p); b["right"] = b.y.expanding().mean(); rep = {"homes": len(rows)}
    for name, ok in (("sure", b[b.p >= b.p[b.right >= .90].min()]), ("likely", b[b.p >= .5])):
        rep[name] = {"cut": round(float(ok.p.min()), 4), "share_of_homes": round(len(ok) / len(rows), 4), "right": round(float(ok.y.mean()), 4)}
    old = E.spell_u[rows]; rep["old"] = {"share_of_homes": round(float((old >= 0).mean()), 4), "right": round(float((old == truth)[old >= 0].mean()), 4)}
    rep["said_and_true"] = {str(k): [round(float(v.p.mean()), 3), round(float(v.y.mean()), 3), len(v)] for k, v in b.groupby(pd.cut(b.p, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1]), observed=True)}
    lgb.train(PAR, lgb.Dataset(X, D.y), 200).save_model(str(LAB / "match_asof.txt")); json.dump(rep, open(LAB / "match_asof.json", "w"), indent=1); print(json.dumps(rep, indent=1))


def apply():
    panel = P2.Panel(TX, verbose=False); E = ES.Epc(panel, panel.month); m = HU.Match(panel, E, ahead=0); model = lgb.Booster(model_file=str(LAB / "match_asof.txt"))
    rows = np.nonzero((E.ym >= E.began) & (panel.ptype >= 0))[0]; u, p = np.full(len(E.ym), -1, "int64"), np.zeros(len(E.ym), "float32")
    for a in range(0, len(rows), 500_000):
        r = rows[a:a + 500_000]; D = m.pairs(r)
        if len(D):
            b = best(D[["i", "u"]], model.predict(D[COL].astype("float32"), num_threads=4)); u[r[b.i.to_numpy()]] = b.u.to_numpy(); p[r[b.i.to_numpy()]] = b.p.to_numpy()
        print(f"{a + len(r):,} of {len(rows):,}", flush=True)
    np.savez(PANEL / "match_asof.npz", u=u, p=p); print("matched at the two cuts:", *(round(float((p[rows] >= c).mean()), 4) for c in cuts().values()))


def cuts():
    r = json.load(open(LAB / "match_asof.json")); return {"sure": r["sure"]["cut"], "likely": r["likely"]["cut"]}


class Epc(ES.Epc):
    """The certificate columns with homes tied to certificates by the learned match instead of the only-candidate rule."""
    def __init__(self, panel, u, p, cut, **kw):
        self._u, self._p, self._cut = u, p, cut; super().__init__(panel, panel.month, **kw)

    def _spells(self, say):
        """Each sale's own match, and the match a home carries forward: the surest up to that sale, never a later one."""
        key = self.panel.key; n = len(key); ok = self._p >= self._cut; self.matched = ok
        d = pd.DataFrame({"g": np.cumsum(np.r_[True, key[1:] != key[:-1]]), "p": np.where(ok, self._p, 0)}); top = d.groupby("g").p.cummax().to_numpy()
        new = np.where(ok & (self._p >= top), np.arange(n), -1); start = np.maximum.accumulate(np.where(np.r_[True, key[1:] != key[:-1]], np.arange(n), 0)); at = np.maximum.accumulate(new); at = np.where(at >= start, at, -1)
        self.spell_u = np.where(at >= 0, self._u[np.maximum(at, 0)], -1); self.spell_p = np.where(at >= 0, self._p[np.maximum(at, 0)], 0).astype("float32")
        say(f"sales since October 2008 matched: {ok[self.ym >= self.began].mean():.1%}; spells with a known UPRN: {(self.spell_u >= 0).mean():.1%}")
        return np.where(ok, self._u, -1)


def columns():
    import screen_catb as SC
    import local_eval as LE
    panel = P2.Panel(TX, verbose=False); z = np.load(PANEL / "match_asof.npz"); rows = SC.test_rows(); years = LE.load_test(str(PANEL))["year"].astype("int64"); k = years <= 2018; rows, years = rows[k], years[k]
    for name, cut in cuts().items():
        E = Epc(panel, z["u"], z["p"], cut); F = E.features(rows, years); F = np.column_stack([F, E.spell_p[rows]]) if name == "likely" else F
        np.save(PANEL / f"test_M_{name}.npy", F.astype("float32")); print(name, F.shape, "known", round(float(np.nanmean(F[:, ES.COLS.index("anchored")])), 4), flush=True); del E


if __name__ == "__main__":
    {"learn": learn, "apply": apply, "columns": columns, "test": lambda: __import__("match_test").main()}[sys.argv[1]]()
