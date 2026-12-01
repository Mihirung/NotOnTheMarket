"""Why did expected sellers rise 5.9% between the 25 and 30 November refreshes?

Scores a fixed random sample of owned homes with the deployed first step (no notices), on the current sale
records, in one of four ways:
  --cut 2026-10 : as this week (sales to October, scored on 1 November)
  --cut 2026-09 : sales after September dropped, scored on 1 October (as last week, but with the extra
                  September and earlier registrations that arrived in the November file)
  --noweights   : the part-registered months count once each (no `late` weights)
Prints mean p, the number of owned homes, expected sellers, and a breakdown by tenure.
Writes nothing outside its own output folder."""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "research/src")
import panel2 as P2  # noqa: E402
import signals as SG  # noqa: E402
import live_sales as LS  # noqa: E402
import lightgbm as lgb  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cut", required=True)
ap.add_argument("--noweights", action="store_true")
ap.add_argument("--mimic", action="store_true", help="thin each postcode area's last six months to how registered they were a month earlier")
ap.add_argument("--drop-new-from", default=None, help="YYYY-MM: drop every new-build sale from that month on")
ap.add_argument("--resale", action="store_true", help="registered shares worked out on resales")
ap.add_argument("--fill", action="store_true")
ap.add_argument("--sample", type=int, default=1_500_000)
ap.add_argument("--out", required=True)
a = ap.parse_args()

LAB = Path("research/outputs/lab")
dep = json.load(open(LAB / "lab_deploy_late.json")); fams = dep["families"]
bst = lgb.Booster(model_file=str(LAB / "model_deploy_late.txt"))
assert bst.feature_name() == SG.columns(fams)

cols = ["key", "year", "month", "price", "ptype", "is_new", "leasehold", "outcode", "postcode"]
tx = pd.read_parquet("research/data/live/transactions.parquet", columns=cols)
ym = tx.year.astype("int64") * 12 + tx.month.astype("int64") - 1
cy, cm = int(a.cut[:4]), int(a.cut[5:])
cut = cy * 12 + cm - 1
if ym.max() > cut:
    tx = tx[ym <= cut].reset_index(drop=True); ym = ym[ym <= cut].reset_index(drop=True)
if a.drop_new_from:
    d = int(a.drop_new_from[:4]) * 12 + int(a.drop_new_from[5:]) - 1
    kn = ~(tx.is_new.to_numpy() & (ym.to_numpy() >= d))
    print("new builds dropped", int((~kn).sum()), flush=True)
    tx = tx[kn].reset_index(drop=True); ym = ym[kn].reset_index(drop=True)
if a.mimic:                                                # the file as it stood a month earlier, area by area
    full = pd.read_parquet("research/data/live/transactions.parquet", columns=["year", "month", "outcode", "is_new"])
    fym = (full.year.to_numpy().astype("int64") * 12 + full.month.to_numpy() - 1); last = int(fym.max())
    cats = pd.Series(full.outcode.cat.categories.astype(str)).str.extract(r"^([A-Z]+)")[0]
    area_codes, area_names = pd.factorize(cats)
    fa = area_codes[full.outcode.cat.codes.to_numpy()]; old = ~full.is_new.to_numpy(); del full
    na = len(area_names); lo = last - 24
    sel = old & (fym >= lo)
    cnt = np.zeros((na, 25)); np.add.at(cnt, (fa[sel], fym[sel] - lo), 1); del fa, fym, sel, old
    def sh(k):                                              # share registered at age k (0 = newest month), by area
        return np.clip(cnt[:, 24 - k] / np.maximum(cnt[:, 24 - k - 12], 1), 0, 1.2)
    # tx shares the full table's outcode categories (same file), so its codes index the same area table
    ta = area_codes[tx.outcode.cat.codes.to_numpy()]
    rng = np.random.default_rng(5); keep = np.ones(len(tx), bool); ymv = ym.to_numpy(); tnew = tx.is_new.to_numpy()
    for j in range(6):                                      # a month earlier, the month now aged j + 1 was aged j
        kq = np.clip(sh(j) / np.maximum(sh(j + 1), 1e-9), 0, 1)
        idx = np.nonzero((ymv == cut - j) & ~tnew)[0]
        keep[idx] = rng.random(len(idx)) < kq[ta[idx]]
    del ta, ymv, tnew
    print("held back", int((~keep).sum()), flush=True)
    tx = tx[keep].reset_index(drop=True); ym = ym[keep].reset_index(drop=True)
share = LS.registered(ym.to_numpy()[~tx.is_new.to_numpy()] if a.resale else ym.to_numpy())                       # {month index: share}, as live_sales.py works it out
day = dt.date(cy + (cm == 12), cm % 12 + 1, 1)
shift, year = P2.clock(day)
late = None if a.noweights else {m + shift: round(1 / max(q, 0.2), 3) for m, q in share.items() if q < 1}
P2.set_last_year(year - 1)
panel = P2.Panel(tx, shift=shift, late=late, fill_new=a.fill)
del tx
lookups = {f: SG.lookup(f, panel.pc_names) for f in fams if f not in SG.TIME_VARYING and f not in SG.ROW_FAMILIES}
s_all = np.nonzero(~panel.sold & (panel.ptype >= 0))[0]
rng = np.random.default_rng(7)
s = np.sort(rng.choice(s_all, size=min(a.sample, len(s_all)), replace=False))
t = np.full(len(s), year, dtype="int32")
p = np.concatenate([bst.predict(P2.full_features(panel, s[i:i + 500_000], t[i:i + 500_000], fams, lookups), num_threads=4)
                    for i in range(0, len(s), 500_000)])
ten = (year - panel.year[s]).astype(int)
band = pd.cut(ten, [-1, 0, 1, 2, 5, 10, 20, 99], labels=["0", "1", "2", "3-5", "6-10", "11-20", "21+"])
tab = pd.DataFrame({"band": band, "p": p}).groupby("band", observed=True).p.agg(["size", "mean"])
tab["share"] = tab["size"] / len(s)
res = {"resale": a.resale, "fill": a.fill, "new_filled": panel.new_filled, "cut": a.cut, "scored_on": day.isoformat(), "shift": shift, "year": year, "weights": late,
       "shares": {f"{m // 12}-{m % 12 + 1:02d}": q for m, q in sorted(share.items())},
       "owned": int(len(s_all)), "mean_p": float(p.mean()), "expected": float(p.mean() * len(s_all)),
       "by_tenure": {k: {"share": round(float(r["share"]), 4), "mean_p": round(float(r["mean"]), 5)} for k, r in tab.iterrows()}}
Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
