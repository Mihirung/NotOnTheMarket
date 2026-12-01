"""National against area-by-area registration weights. 1 October 2024 is scored by the deployed late model on the
held-out tenth of homes, with its last months hidden as the November 2026 file hides its own: resales at each
postcode area's own registered share for that age of month, new builds almost entirely (their share by age, ten
months back). The hidden sales are then counted up with one national share per month (as the live site does now)
or one share per area and month. Level (mean p against the share that sold six to eighteen months after) and
ranking (sellers in the best tenth of each district, times random). Writes only its own output."""
import argparse
import datetime as dt
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "research/src")
import panel2 as P2  # noqa: E402
import signals as SG  # noqa: E402
import live_sales as LS  # noqa: E402
from live_check import lift  # noqa: E402
import lightgbm as lgb  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--hide", choices=["none", "real"], required=True)
ap.add_argument("--weights", choices=["none", "nat", "area", "resale"], default="none")
ap.add_argument("--fill", action="store_true")
ap.add_argument("--out", required=True)
a = ap.parse_args()

LAB = Path("research/outputs/lab")
fams = json.load(open(LAB / "lab_deploy_late.json"))["families"]
bst = lgb.Booster(model_file=str(LAB / "model_deploy_late.txt"))
DAY = dt.date(2024, 10, 1)
shift, T = P2.clock(DAY)
d0 = DAY.year * 12 + DAY.month - 1
P2.set_last_year(2027)
tx = pd.read_parquet("research/data/live/transactions.parquet")
ym = tx.year.to_numpy().astype(np.int64) * 12 + tx.month.to_numpy() - 1
oc_area, areas = pd.factorize(P2.area_of_outcodes(tx.outcode.cat.categories))
a_of = oc_area[tx.outcode.cat.codes.to_numpy()]; new = tx.is_new.to_numpy()
late, n_hidden, info = None, 0, {}
if a.hide == "real":
    last = int(ym.max()); K = 300
    def counts(sel, m):
        return np.bincount(a_of[sel & (ym == m)], minlength=len(areas)).astype(float)
    hide = np.zeros(len(tx), bool); rng = np.random.default_rng(11)
    for k in range(10):
        m_now, m_bt = last - k, d0 - 1 - k                  # the month of that age in the file, and in the backtest
        nn, nb = new & (ym == m_now), new & (ym == m_now - 12)
        q_new = min(1.0, nn.sum() / max(nb.sum(), 1))
        idx = np.nonzero(new & (ym == m_bt))[0]
        hide[idx] = rng.random(len(idx)) > q_new
        info[f"new_age{k}"] = round(float(q_new), 3)
        if k < 6:
            a1, b1 = counts(~new, m_now), counts(~new, m_now - 12)
            q_nat = min(1.0, a1.sum() / b1.sum())
            q_area = np.minimum(1.0, (a1 + K * q_nat) / (b1 + K))
            idx = np.nonzero(~new & (ym == m_bt))[0]
            hide[idx] = rng.random(len(idx)) > q_area[a_of[idx]]
            info[f"resale_age{k}"] = round(float(q_nat), 3)
            info[f"resale_age{k}_area_range"] = [round(float(np.percentile(q_area, p)), 3) for p in (10, 90)]
    n_hidden = int(hide.sum())
    keep = ~hide; del hide
    tx = tx[keep].reset_index(drop=True); ym = ym[keep]; del keep
    # what the live site would see in a file that ends with the backtest day's month before
    vis = ym <= d0 - 1
    if a.weights == "nat":
        share = LS.registered(ym[vis])
        late = {m + shift: round(1 / max(q, 0.2), 3) for m, q in share.items() if q < 1}
        info["weights"] = {str(k): v for k, v in late.items()}
    elif a.weights == "resale":
        share = LS.registered(ym[vis & ~tx.is_new.to_numpy()])
        late = {m + shift: round(1 / max(q, 0.2), 3) for m, q in share.items() if q < 1}
        info["weights"] = {str(k): v for k, v in late.items()}
    elif a.weights == "area":
        share = LS.registered_by_area(ym[vis], tx.outcode[vis])
        late = {m + shift: {ar: round(1 / max(q, 0.2), 3) for ar, q in s.items()} for m, s in share.items()
                if min(s.values()) < 1}
        info["weights_median"] = {str(k): float(np.median(list(v.values()))) for k, v in late.items()}
        info["weights_range"] = {str(k): [min(v.values()), max(v.values())] for k, v in late.items()}
del ym, a_of, new; gc.collect()
panel = P2.Panel(tx, verbose=True, shift=shift, late=late, fill_new=(T - 1) if a.fill else False); del tx; gc.collect()
lookups = {f: SG.lookup(f, panel.pc_names) for f in fams if f not in SG.TIME_VARYING and f not in SG.ROW_FAMILIES}
spells = np.nonzero(panel.bucket < 10)[0]
rows, years, _ = panel.expand(spells, y_from=T, y_to=T)
end = panel.end_year[rows].astype(np.int64) * 12 + panel.month[np.minimum(rows + 1, len(panel.month) - 1)] - 1
y = (panel.sold[rows] & (end >= T * 12 + 6) & (end < T * 12 + 18)).astype(np.uint8)
p = np.concatenate([bst.predict(P2.full_features(panel, rows[i:i + 500_000], years[i:i + 500_000], fams, lookups), num_threads=4)
                    for i in range(0, len(rows), 500_000)])
london = np.isin(P2.area_of_outcodes(panel.oc_names)[panel.oc[rows]], ["E", "EC", "N", "NW", "SE", "SW", "W", "WC"])
res = {"hide": a.hide, "weights": a.weights, "fill": a.fill, "new_filled": panel.new_filled, "hidden": n_hidden, "homes": int(len(rows)), "info": info,
       "mean_p": float(p.mean()), "sold_later": float(y.mean()), "ratio": float(p.mean() / y.mean()),
       "ratio_london": float(p[london].mean() / y[london].mean()), "ratio_rest": float(p[~london].mean() / y[~london].mean()),
       "lift": lift(p, y, panel.oc[rows], panel.block[rows])}
Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "info"}, indent=1))
