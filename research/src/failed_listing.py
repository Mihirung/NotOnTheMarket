"""Homes that were got ready for sale and did not sell: how likely are they to sell next, and does the live model know?

A listing that comes down unsold is in no open data. The nearest thing we hold is an energy certificate lodged for a sale since
the owner moved in, with no sale after it. One is needed to market a home unless an older one is still in date (ten years), so this
finds only some of the failed listings, and it cannot say when one came down or whether the home is on the market now.

Which property a home is comes from home_place.py, run again as it would have been on each 1 January: only the sales and
certificates before that day, and none of the Land Registry's own answers (published since August 2026, for homes that sold). Today's
match must not be used for this: it ties some homes to a property because a certificate came just before their later sale.

    python failed_listing.py place <folder> 2021 2022 2023 2024 2025     a tenth of the postcode districts, as of each 1 January
    python failed_listing.py score <folder>                              the live model's figures on the same homes and days
    python failed_listing.py test  <folder>                              writes outputs/signals/FAILED_LISTING.json
    python failed_listing.py test  <folder> yes                          the same without homes that are probably on the market: FAILED_LISTING_OFF.json

The folder holds property numbers: keep it out of git. PYTHONPATH=research/src. The addresses behind home_place.py are licensed for
private, non-commercial use and price information only.
"""
import glob
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUT = Path("research/outputs/signals"); TX = "research/data/live/transactions.parquet"; SHARE = 10; T0 = time.time(); BOOT = 500
EDGES = [0, 3, 6, 9, 12, 18, 24, 36, 60, 121]; BANDS = ["No sale certificate"] + [f"{a} to {b - 1} months ago" for a, b in zip(EDGES, EDGES[1:])]
PAR = dict(objective="binary", learning_rate=.05, num_leaves=15, min_data_in_leaf=2000, verbose=-1, num_threads=4, feature_fraction=.8, seed=1)


def say(*a):
    print(f"{time.time() - T0:4.0f} s", *a, flush=True)


def sales():
    t = pq.read_table(TX, columns=["key", "year", "month", "price"]); k = t["key"].to_numpy(); ym = t["year"].to_numpy().astype("int32") * 12 + t["month"].to_numpy().astype("int32") - 1; p = t["price"].to_numpy(); o = np.lexsort((ym, k)); return k[o], ym[o], p[o]


def before(keys, k, v, day):
    """For each key, the place in v (sorted by key, then v) of its latest entry before day, and how many there are."""
    lo = np.searchsorted(k, keys); hi = np.searchsorted(k, keys, side="right"); n = np.r_[0, np.cumsum(v < day)]; q = n[hi] - n[lo]; return lo + q - 1, q, hi


def place(D, *years):
    import home_place as HP
    z, u = HP.load(); pcs = pd.Index(pd.read_parquet(TX, columns=["postcode"]).postcode.astype("category").cat.categories.astype(str))
    assert len(pcs) == len(z["pclo"]); dist = pcs.str.split(" ").str[0]; mine = (pd.util.hash_array(dist.to_numpy(dtype=object)) % SHARE == 3)[z["pc"]]; k, ym, price = sales(); y = ym // 12; med = pd.Series(np.log(np.maximum(price, 1))).groupby(y).median(); model = lgb.Booster(model_file=str(HP.MODEL)); cut = {int(a): b["cut"] for a, b in json.load(open(HP.REPORT))["shared_out"]["kinds"].items()}
    z["off"][:] = -1                                                                     # not known to anyone on those days
    for Y in years:
        T = (Y - 1995) * 12; day = Y * 12; i, q, _ = before(z["key"], k, ym, day); had = q > 0; i = np.maximum(i, 0); HP.T_TEST = T
        z["m_then"] = np.where(had, ym[i] - 1995 * 12, -1).astype("int32"); z["adj_then"] = np.where(had, np.log(np.maximum(price[i], 1)) - med.reindex(y[i]).to_numpy(), np.nan).astype("float32")
        c = HP.certificates(z, u, T); use = mine & z["fits"] & had; a = HP.answers(model, z, u, c, T, use); r = a.r.to_numpy(); a["key"] = z["key"][r]; a["ok"] = a.p.to_numpy() >= pd.Series(HP.kinds(z, r)).map(cut).to_numpy(); a["pc"] = z["pc"][r]; a["district"] = pd.Categorical(dist[z["pc"][r]]); a["bought"] = z["m_then"][r] + 1995 * 12
        twice = a.ok & a.uprn.where(a.ok, -1).duplicated(keep=False); a.loc[twice, "ok"] = False; a[["key", "uprn", "p", "ok", "pc", "district", "bought"]].to_parquet(f"{D}/then_{Y}.parquet"); say(Y, f"{len(a):,} homes; placed {a.ok.mean():.1%}")


def score(D):
    import live_check as LC
    import panel2 as P2
    import signals as SG
    F = {int(f[-12:-8]): f for f in sorted(glob.glob(f"{D}/then_*.parquet"))}; fams = json.load(open(LC.LAB / "lab_deploy.json"))["families"] + ["EPC"]; P2.set_last_year(2027); panel = P2.Panel(LC.LIVE / "transactions.parquet", verbose=False); look = {f: SG.lookup(f, panel.pc_names) for f in fams if f not in SG.TIME_VARYING and f not in SG.ROW_FAMILIES}
    B = {n: lgb.Booster(model_file=str(LC.LAB / f"{n}.txt")) for n in ("model_deploy", "model_deploy_late")}; say("panel read")
    for Y, f in F.items():
        keys = np.unique(pd.read_parquet(f, columns=["key"]).key.to_numpy()); sp = np.flatnonzero(np.isin(panel.key, keys)); rows, yrs, _ = panel.expand(sp, y_from=Y, y_to=Y); r = {n: [] for n in B}
        for a in range(0, len(rows), 150000):
            X = P2.full_features(panel, rows[a:a + 150000], yrs[a:a + 150000], fams, look); [r[n].append(b.predict(X[:, :b.num_feature()], num_threads=4).astype("float32")) for n, b in B.items()]
        pd.DataFrame({"key": panel.key[rows], **{n: np.concatenate(v) for n, v in r.items()}}).to_parquet(f"{D}/score_{Y}.parquet"); say(Y, f"{len(rows):,} scored")


if __name__ == "__main__":
    a = sys.argv; {"place": lambda: place(a[2], *map(int, a[3:])), "score": lambda: score(a[2]), "test": lambda: __import__("failed_listing_test").main(*a[2:])}[a[1]]()
