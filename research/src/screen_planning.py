"""Screen: do planning applications help find homes that will sell but are not yet listed?

The columns are those of planning_signals.py (PLAN). The test is the one in screen_facts.py: a small second
model on the deployed model's prediction, with the first certificate family, aimed at homes that sell later
and were not yet listed on the scoring day (listed_truth.py), fitted on one test year and scored on the other.
The gain is the same second step with and without the planning columns.

Only homes the fetched councils cover on the scoring day are used, on both sides, so the gain is what
planning adds where it is known; the share of homes covered is reported beside it.

    python screen_planning.py

Writes research/outputs/signals/SCREEN_PLANNING.json and .md. The columns for the test homes are kept in
research/data/panel3/test_PLAN.npy (with the councils they were built from) so the screen reruns quickly.
"""
import gc
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

import epc_signals as ES
import local_eval as LE
import planning_signals as PS
import screen_catb as SC
import screen_late as SL

PANEL, LAB, OUT = SL.PANEL, SL.LAB, SL.OUT
FIRST = [f"{SL.CUR}@100.npy"]


def test_postcodes():
    pcs = pd.read_parquet(PANEL / "postcodes.parquet").postcode.to_numpy()
    out = []
    for c in (0, 1):
        yr = np.load(PANEL / f"year_{c}.npy"); m = (yr >= 2017) & (yr <= 2019)
        out.append(pcs[np.load(PANEL / f"pc_{c}.npy")[m]])
    return np.concatenate(out)


def columns(rows, years):
    f, meta = PANEL / "test_PLAN.npy", PANEL / "test_PLAN.json"
    councils = PS.complete_councils()
    if f.exists() and meta.exists() and json.load(open(meta)) == {"cols": PS.COLS, "councils": councils}:
        return np.load(f)
    import panel2 as P2
    tx = pd.read_parquet(SL.TX, columns=["key", "year", "month", "postcode"])
    tx = tx[tx.year <= P2.Y1].reset_index(drop=True)                 # as panel2.Panel reads it, so rows index it
    pl = PS.Plans(tx.key.to_numpy(), tx.postcode.astype(str).to_numpy())
    key = tx.key.to_numpy()[rows]
    bought = tx.year.to_numpy()[rows].astype(np.int64) * 12 + tx.month.to_numpy()[rows] - 1
    del tx; gc.collect()
    pcs = test_postcodes()
    X = pl.features(key, pcs, bought, np.asarray(years, np.int64) * 12)
    np.save(f, X); json.dump({"cols": PS.COLS, "councils": councils}, open(meta, "w"))
    return X


def main():
    t = LE.load_test(PANEL); rows = SC.test_rows(); ym = SL.end_ym()
    assert len(rows) == len(t["y"]) == len(ym)
    N = columns(rows, t["year"])
    E = np.vstack([np.load(PANEL / f"R_EPC_{c}.npy")[np.load(PANEL / f"year_{c}.npy") >= 2017] for c in (0, 1)]).astype("float32")
    first = next(f for f in FIRST if (LAB / "preds" / f).exists())
    p = np.load(LAB / "preds" / first).astype(np.float64)
    ix = {c: i for i, c in enumerate(PS.COLS)}
    cov_all = N[:, ix["covered"]] > 0
    keep = (t["year"] <= 2018) & cov_all
    share_covered = float(cov_all[t["year"] <= 2018].mean())
    print(f"test home-years 2017-2018: {int((t['year'] <= 2018).sum()):,}; covered by planning: {100 * share_covered:.1f}%", flush=True)
    tk = {k: v[keep] for k, v in t.items()}
    N, E, p, ym = N[keep], E[keep], p[keep], ym[keep]
    year, ten = tk["year"].astype(np.int64), tk["tenure"]
    start = year * 12
    frac = np.load(PANEL / "test_listed_after.npy").astype(np.float64)[keep]
    later = ((ym >= start + 6) & (ym < start + 18)).astype(np.float64)
    late = later * frac                                           # sells later and was not yet listed on the scoring day
    far = ((ym >= start + 9) & (ym < start + 18)).astype(np.float64)

    # what the columns say on their own
    tabs = []
    has = N[:, ix["own_n"]] > 0
    for lab, m in (("all covered homes", np.ones(len(late), bool)),
                   ("no application since buying", ~has),
                   ("an application since buying", has),
                   ("latest still pending", has & (N[:, ix["last_pending"]] > 0)),
                   ("latest approved", has & (N[:, ix["last_approved"]] > 0)),
                   ("latest approved, lodged in the last 12 months", has & (N[:, ix["last_approved"]] > 0) & (N[:, ix["own_months"]] <= 12)),
                   ("latest refused", has & (N[:, ix["last_refused"]] > 0)),
                   ("latest withdrawn", has & (N[:, ix["last_withdrawn"]] > 0)),
                   ("latest a big extension", has & (N[:, ix["last_big"]] > 0)),
                   ("latest a loft", has & (N[:, ix["last_loft"]] > 0)),
                   ("latest a new home on the plot", has & (N[:, ix["last_new_home"]] > 0)),
                   ("latest a conversion to flats", has & (N[:, ix["last_split"]] > 0)),
                   ("latest a lawful development certificate", has & (N[:, ix["last_lawful"]] > 0)),
                   ("latest minor works", has & (N[:, ix["last_minor"]] > 0)),
                   ("applications before the owner bought", N[:, ix["before_n"]] > 0)):
        tabs.append({"homes": lab, "home_years": int(m.sum()), "sells_later": round(float(late[m].mean()), 4) if m.any() else None,
                     "nine_months_out": round(float(far[m].mean()), 4) if m.any() else None,
                     "first_step_said": round(float(p[m].mean()), 4) if m.any() else None})
        print(tabs[-1], flush=True)

    lp = np.clip(p, 1e-6, 1 - 1e-6)
    use = [c for c in PS.COLS if c != "covered"]
    Z = np.column_stack([np.log(lp / (1 - lp)), ten, E, N[:, [ix[c] for c in use]]])
    names = ["model", "tenure"] + ES.COLS + use; nb = 2 + len(ES.COLS)
    jx = {c: nb + i for i, c in enumerate(use)}
    sets = {"second step": list(range(nb)), "with all": list(range(Z.shape[1]))}
    for g, cols in PS.GROUPS.items():
        sets[f"with {g}"] = list(range(nb)) + [jx[c] for c in cols]
    pred = {k: np.empty(len(late)) for k in sets}
    par = dict(objective="cross_entropy", learning_rate=0.04, num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.9,
               bagging_fraction=0.7, bagging_freq=1, lambda_l2=10, verbose=-1, seed=7, num_threads=4)
    gains = {}
    for a, c in ((2017, 2018), (2018, 2017)):
        tr, te = year == a, year == c
        for k, cols in sets.items():
            m = lgb.train(par, lgb.Dataset(Z[tr][:, cols], late[tr], feature_name=[names[i] for i in cols], init_score=Z[tr, 0]), 250)
            pred[k][te] = Z[te, 0] + m.predict(Z[te][:, cols], raw_score=True)
            if k == "with all":
                g = m.feature_importance("gain"); gains[a] = {names[i]: round(float(v / g.sum()), 3) for i, v in zip(cols, g)}
    R = {"first_step": first, "share_covered": round(share_covered, 4), "councils": len(PS.complete_councils()),
         "rows": int(len(late)), "later_sellers": int(late.sum()), "what_the_columns_say": tabs, "gain_share": gains, "bands": {}}
    f = lambda v: f"{v[0]:+.3f} ({v[1]:+.3f} to {v[2]:+.3f})"       # noqa: E731
    md = ["# Screen: planning applications and homes not yet on the market", "",
          f"First step: `{first}`. Homes in the {R['councils']} councils fetched in full, {100 * share_covered:.0f}% of test",
          "home-years. Homes that sell later and were not yet listed on the scoring day, found in the best tenth of each",
          "postcode district, times random, test years 2017 and 2018. Each gain is against the same second step (which",
          "has the first certificate family) without the planning columns. Ranges are 95% and cover sampling only.", "",
          "| Owners | First step | Second step | With planning | Gain | Gain, nine months out or more | "
          + " | ".join(g.capitalize() for g in PS.GROUPS) + " |",
          "|---|---|---|---|---|---|" + "---|" * len(PS.GROUPS)]
    for nm, lo, hi in LE.TENURE:
        L = LE.Local(tk, lo, hi); L.y = late[L.keep]
        tops = {k: L.top_mask(v[L.keep]) for k, v in pred.items()}; tops["first step"] = L.top_mask(p[L.keep])
        res = {k: round(L.lift(v), 4) for k, v in tops.items()}
        res["gain"] = {}

        def gain(k):
            rng = np.random.default_rng(3); dd = []
            for _ in range(SL.BOOT):
                w = rng.poisson(1.0, LE.N_BLOCKS).astype(float)[L.block]
                dd.append(L.lift(tops[k], w) - L.lift(tops["second step"], w))
            return [round(L.lift(tops[k]) - L.lift(tops["second step"]), 4)] + [round(float(np.percentile(dd, q)), 4) for q in (2.5, 97.5)]
        for k in sets:
            if k != "second step":
                res["gain"][k] = gain(k)
        L.y = far[L.keep]; res["gain_nine_months_out"] = gain("with all")
        R["bands"][nm] = res
        md.append(f"| {nm} | {res['first step']:.3f} | {res['second step']:.3f} | {res['with all']:.3f} | {f(res['gain']['with all'])} | "
                  f"{f(res['gain_nine_months_out'])} | " + " | ".join(f(res["gain"][f"with {g}"]) for g in PS.GROUPS) + " |")
        print(nm, res, flush=True)
    md += ["", "## What the columns say on their own (covered homes)", "",
           "| Homes on 1 January | Home-years | Sell later, not yet listed | Complete nine months out or more | The model said (calendar year) |",
           "|---|---|---|---|---|"]
    md += [f"| {r['homes']} | {r['home_years']:,} | {100 * (r['sells_later'] or 0):.2f}% | {100 * (r['nine_months_out'] or 0):.2f}% | "
           f"{100 * (r['first_step_said'] or 0):.2f}% |" for r in tabs]
    md.append("")
    print("gain share", {a: sorted(g.items(), key=lambda kv: -kv[1])[:12] for a, g in gains.items()}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(R, open(OUT / "SCREEN_PLANNING.json", "w"), indent=1)
    (OUT / "SCREEN_PLANNING.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    main()
