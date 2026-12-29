"""Does the live model's chance match recent sales, and can a small last step put right where it does not?

chance_check.py found the chance too high for dear homes and too low for cheap ones in 2017 and 2018. This asks the same of the
deployed model on 1 October 2022, 2023 and 2024, against the sales that completed six to eighteen months later, on the tenth of
homes never used to fit it. It was fitted to 2018, so every day here is years past anything it has seen, as today is.

    python research/src/chance_days.py day 2024-10-01    scores one day; writes data/panel3/chance_<day>.npz        (4 minutes, 9 GB)
    python research/src/chance_days.py test              sold against said, then the last step: learned on the earlier days,
                                                         tested on the later; writes outputs/signals/CHANCE_DAYS.json and .md
    python research/src/chance_days.py fit               the step the live score uses (export_site_v5.py), if one passed: lab/chance_step.txt
"""
import datetime as dt
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

LAB, OUT, PANEL = Path("research/outputs/lab"), Path("research/outputs/signals"), Path("research/data/panel3")
DAYS = ["2022-10-01", "2023-10-01", "2024-10-01"]
LONDON = ["E", "EC", "N", "NW", "SE", "SW", "W", "WC"]
MODEL = LAB / "chance_step.txt"


def day(when):
    import panel2 as P2
    import signals as SG
    fams = json.load(open(LAB / "lab_deploy_late.json"))["families"]; bst = lgb.Booster(model_file=str(LAB / "model_deploy_late.txt")); shift, T = P2.clock(dt.date.fromisoformat(when)); P2.set_last_year(2028)
    panel = P2.Panel(pd.read_parquet("research/data/live/transactions.parquet"), verbose=False, shift=shift); lookups = {f: SG.lookup(f, panel.pc_names) for f in fams if f not in SG.TIME_VARYING and f not in SG.ROW_FAMILIES}
    rows, years, _ = panel.expand(np.nonzero(panel.bucket < 10)[0], y_from=T, y_to=T); end = panel.end_year[rows].astype(np.int64) * 12 + panel.month[np.minimum(rows + 1, len(panel.month) - 1)] - 1; sold = panel.sold[rows]
    p = np.concatenate([bst.predict(P2.full_features(panel, rows[i:i + 500_000], years[i:i + 500_000], fams, lookups), num_threads=4) for i in range(0, len(rows), 500_000)])
    d, by = panel.oc[rows], panel.year[rows] - P2.Y0; value = panel.price[rows] * panel.d_med[d, T - 1 - P2.Y0] / np.maximum(panel.d_med[d, by], 1); area = pd.factorize(P2.area_of_outcodes(panel.oc_names)); names = np.asarray(area[1]).astype(str)
    np.savez(PANEL / f"chance_{when}.npz", p=p.astype("float32"), y=(sold & (end >= T * 12 + 6) & (end < T * 12 + 18)), later=(sold & (end >= T * 12 + 9) & (end < T * 12 + 18)), value=value.astype("float32"), kind=panel.ptype[rows], tenure=(T - panel.year[rows]).astype("int16"), district=d.astype("int32"), block=panel.block[rows], area=area[0][d].astype("int16"), areas=names, price=panel.price[rows].astype("float32"))
    y = np.load(PANEL / f"chance_{when}.npz")["y"]; print(when, f"{len(rows):,} homes, said {p.mean():.4f}, sold {y.mean():.4f}, ratio {y.mean() / p.mean():.3f}", flush=True)


BANDS = {"value": [0, .1, .25, .5, .75, .9, .97, .99, 1.0001], "chance": [0, .02, .03, .04, .05, .06, .08, .10, .15, 1]}
STEPS = {"value": ["lp", "v_nat", "v_here"], "value and kind": ["lp", "v_nat", "v_here", "kind", "tenure"], "and London": ["lp", "v_nat", "v_here", "kind", "tenure", "london"]}
PAR = dict(objective="binary", learning_rate=.05, num_leaves=8, min_data_in_leaf=5000, lambda_l2=20., feature_fraction=1., bagging_fraction=.8, bagging_freq=1, max_bin=63, verbose=-1, num_threads=4, seed=7)
ROUNDS = 150
logit = lambda p: np.log(p / (1 - p))                                                                                        # noqa: E731


def level(raw, mean):
    """Chances from log-odds, moved all together so they average `mean`."""
    lo, hi = -3., 3.
    for _ in range(40):
        c = (lo + hi) / 2; lo, hi = (c, hi) if (1 / (1 + np.exp(-(raw + c)))).mean() < mean else (lo, c)
    return 1 / (1 + np.exp(-(raw + c)))


def by_value(d, district):
    """What a home is worth against the country's and its postcode district's middle home."""
    v = np.log(d.value.clip(30_000, 5_000_000)); d["v_nat"] = v - v.median(); d["v_here"] = v - v.groupby(district).transform("median"); return v


def fit():
    """The step the live score uses, learned on every day held, if the test passed."""
    r = json.load(open(OUT / "CHANCE_DAYS.json")); assert r["use"] in STEPS, "no step passed its test"; D = [read(w) for w in DAYS]; old = pd.concat([d.assign(o=logit(level(d.lp.to_numpy(), d.y.mean()))) for d in D], ignore_index=True)
    m = lgb.train(PAR, lgb.Dataset(old[STEPS[r["use"]]], old.y, init_score=old.o), ROUNDS); m.save_model(str(MODEL)); print("fitted on", f"{len(old):,}", "homes:", STEPS[r["use"]])


def corrected(out):
    """The live table's chances (export_site_v5.py score) put right by value, their national mean unchanged: the level is judged elsewhere."""
    m = lgb.Booster(model_file=str(MODEL)); p = out.p_sale.to_numpy().astype(float); d = pd.DataFrame({"lp": logit(np.clip(p, 1e-6, 1 - 1e-6)), "value": out.est_value.to_numpy(), "kind": out.ptype.astype(str).map({"D": 0, "S": 1, "T": 2, "F": 3}).to_numpy(), "tenure": out.tenure.to_numpy()})
    names = out.postcode.cat.categories.astype(str); out_of = pd.factorize(names.str.rsplit(" ", n=1).str[0]); d["district"] = out_of[0][out.postcode.cat.codes]; area = np.asarray(out_of[1].str.extract(r"^([A-Z]+)")[0]); d["london"] = np.isin(area, LONDON)[d.district].astype(int)
    by_value(d, d.district); raw = d.lp.to_numpy() + np.concatenate([m.predict(d[m.feature_name()][i:i + 2_000_000], raw_score=True, num_threads=4) for i in range(0, len(d), 2_000_000)]); return level(raw, p.mean()).astype("float32")


def read(when):
    z = np.load(PANEL / f"chance_{when}.npz", allow_pickle=False); d = pd.DataFrame({k: z[k] for k in ("p", "y", "later", "value", "kind", "tenure", "district", "block", "area")}); d["y"] = d.y.astype(float); d["area"] = z["areas"][d.area]
    d["lp"] = logit(np.clip(d.p.astype(float), 1e-6, 1 - 1e-6)); v = by_value(d, d.district); d["london"] = d.area.isin(LONDON).astype(int); d["rank"] = v.rank(pct=True); return d


def ratios(d, e):
    top = e >= np.quantile(e, .75); out = {}
    for n, g in {"value": pd.cut(d["rank"], BANDS["value"], labels=["cheapest tenth", "10 to 25%", "25 to 50%", "50 to 75%", "75 to 90%", "90 to 97%", "97 to 99%", "dearest 1%"]), "chance": pd.cut(pd.Series(e), BANDS["chance"]), "kind": pd.Series(d.kind.map({0: "Detached", 1: "Semi", 2: "Terraced", 3: "Flat"})), "place": pd.Series(np.where(d.london == 1, "London", "Elsewhere"))}.items():
        for w, m in (("all", np.ones(len(d), bool)), ("top", top)):
            t = pd.DataFrame({"g": g[m], "y": d.y[m], "e": e[m]}).groupby("g", observed=True).agg(n=("y", "size"), y=("y", "mean"), e=("e", "mean"), k=("y", "sum")); out[f"{n}_{w}"] = {str(i): [int(r.n), round(r.y * 100, 2), round(r.e * 100, 2), round(r.y / r.e, 3), round(1.96 / np.sqrt(max(r.k, 1)), 3)] for i, r in t.iterrows()}
    return out


def test():
    from live_check import lift
    D = {w: read(w) for w in DAYS if (PANEL / f"chance_{w}.npz").exists()}; R = {"days": {}, "steps": {}}
    for w, d in D.items():
        R["days"][w] = {"homes": len(d), "said": round(float(d.p.mean()), 5), "sold": round(float(d.y.mean()), 5), **ratios(d, level(d.lp.to_numpy(), d.y.mean()))}; print(w, len(d), R["days"][w]["said"], R["days"][w]["sold"], json.dumps(R["days"][w]["value_all"]), json.dumps(R["days"][w]["place_all"]), flush=True)
    for w in list(D)[1:]:                                                                         # learned only on days before
        old = pd.concat([D[x].assign(o=logit(level(D[x].lp.to_numpy(), D[x].y.mean()))) for x in D if x < w], ignore_index=True); d = D[w]; now = level(d.lp.to_numpy(), d.y.mean()); L = lambda e: round(float(-(d.y * np.log(e) + (1 - d.y) * np.log(1 - e)).mean()), 6); r = R["steps"][w] = {"as now": {"log_loss": L(now), "lift": lift(now, d.y.to_numpy(), d.district.to_numpy(), d.block.to_numpy()), "lift_later": lift(now, d.later.to_numpy(float), d.district.to_numpy(), d.block.to_numpy()), **ratios(d, now)}}       # noqa: E731
        for n, cols in STEPS.items():
            m = lgb.train(PAR, lgb.Dataset(old[cols], old.y, init_score=old.o), ROUNDS); e = level(d.lp.to_numpy() + m.predict(d[cols], raw_score=True), d.y.mean()); r[n] = {"log_loss": L(e), "lift": lift(e, d.y.to_numpy(), d.district.to_numpy(), d.block.to_numpy()), "lift_later": lift(e, d.later.to_numpy(float), d.district.to_numpy(), d.block.to_numpy()), **ratios(d, e)}
        for n, v in r.items():
            print(w, n, v["log_loss"], v["lift"], v["lift_later"], {k: x[3] for k, x in v["value_all"].items()}, {k: x[3] for k, x in v["value_top"].items()}, {k: x[3] for k, x in v["chance_top"].items()}, {k: x[3] for k, x in v["place_all"].items()}, flush=True)
    json.dump(R, open(OUT / "CHANCE_DAYS.json", "w"), indent=1)

if __name__ == "__main__":
    {"day": lambda: [day(d) for d in sys.argv[2:]], "test": lambda: test(), "fit": lambda: fit()}[sys.argv[1]]()
