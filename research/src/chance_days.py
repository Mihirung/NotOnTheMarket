"""Does the live model's chance match later sales, and can a small last step put right where it does not?

chance_check.py found the chance too high for dear homes and big plots in 2017 and 2018. This asks the same of the deployed
model on 1 October of 2019 to 2024, against the sales that completed six to eighteen months later, on the tenth of homes never
used to fit it. It was fitted to 2018, so every day here is past anything it has seen, as today is.

First try (2022 to 2024, a step on value learned on the days before): failed. The tilt by value comes and goes with the market.
It also learned from the day one year before, whose sales run on for eighteen months and would not have been known. Second try,
set down before 2019 to 2021 were scored: steps on the kind of home, which leaned the same way on all three days, each learned
only on days at least two years before the one it is used on, whose outcomes were in by then.

    python research/src/chance_days.py day 2024-10-01    scores one day; writes data/panel3/chance_<day>.npz        (4 minutes, 9 GB)
    python research/src/chance_days.py test              writes outputs/signals/CHANCE_DAYS.json and .md             (5 minutes)
    python research/src/chance_days.py tail              the highest chances alone; writes lab/chance_tail.json (used by export_site_v5.py)
                                                         and outputs/signals/CHANCE_TAIL.md                           (a minute)

The second try failed too: detached homes were under-promised in 2019 and over-promised after. No step by value or kind is used.
What does recur is that the few homes given over 15% sell less often than that, and `tail` eases them.
"""
import datetime as dt
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

LAB, OUT, PANEL = Path("research/outputs/lab"), Path("research/outputs/signals"), Path("research/data/panel3")
DAYS = [f"{y}-10-01" for y in range(2019, 2025)]
USED = DAYS[2:]                                         # each step is learned on the days two years or more before
LONDON = ["E", "EC", "N", "NW", "SE", "SW", "W", "WC"]
ABOVE, TAIL = .10, LAB / "chance_tail.json"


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
STEPS = {"kind": ["lp", "kind"], "kind and years": ["lp", "kind", "tenure"], "kind, years and value": ["lp", "v_nat", "v_here", "kind", "tenure"], "value": ["lp", "v_nat", "v_here"]}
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


def ease(lp, spec):
    """Log-odds with the part above `above` drawn in: nothing changes below it, and who is ahead of whom never does."""
    k = logit(spec["above"]); return np.where(lp > k, k + spec["slope"] * (lp - k), lp)


def tail():
    """The very highest chances, eased. One number, the slope of the log-odds above 10%, learned on the days two years or more before and used on
    1 October 2021 to 2024. It passes if the fit above 10% is better on every one of the four; then it is learned again on all six and used."""
    from scipy.optimize import minimize_scalar
    T = {}
    for w in DAYS:
        d = read(w); e = level(d.lp.to_numpy(), d.y.mean()); m = e >= ABOVE; T[w] = (logit(e[m]), d.y.to_numpy()[m])
    P = lambda x, b: 1 / (1 + np.exp(-ease(x, {"above": ABOVE, "slope": b}))); loss = lambda b, ws: -sum(float((y * np.log(P(x, b)) + (1 - y) * np.log(1 - P(x, b))).sum()) for x, y in (T[w] for w in ws)); learn = lambda ws: float(minimize_scalar(loss, bounds=(0, 2), args=(ws,), method="bounded").x)      # noqa: E731
    R = {"above": ABOVE, "days": {}}; bands = [(ABOVE, .15), (.15, .20), (.20, .30), (.30, 1)]
    for w in USED:
        b = learn([x for x in DAYS if int(x[:4]) <= int(w[:4]) - 2]); x, y = T[w]; R["days"][w] = {"slope": round(b, 3), "fit_change": round(loss(b, [w]) - loss(1, [w]), 2), "homes": len(y), "sold": round(float(y.mean()), 4), "said": round(float(P(x, 1).mean()), 4), "eased": round(float(P(x, b).mean()), 4)}
    R["passes"] = all(v["fit_change"] < 0 for v in R["days"].values()); R["slope"] = round(learn(DAYS), 3); X, Y = (np.concatenate([T[w][i] for w in DAYS]) for i in (0, 1)); e = P(X, 1)
    R["bands"] = {f"{a:.0%} to {b:.0%}" if b < 1 else f"over {a:.0%}": [int(q.sum()), round(float(Y[q].mean()), 4), round(float(1.96 * np.sqrt(Y[q].mean() * (1 - Y[q].mean()) / q.sum())), 4), round(float(e[q].mean()), 4), round(float(P(X[q], R["slope"]).mean()), 4)] for a, b in bands for q in [(e >= a) & (e < b)]}
    json.dump(R, open(TAIL, "w"), indent=1); md = ["# The very highest chances, eased", "", " ".join(x.strip() for x in tail.__doc__.split("\n")), "", "| Used on | Slope learned before | Homes over 10% | Sold | We said | Eased | Fit (below 0 is better) |", "|---|---|---|---|---|---|---|"] + [f"| {w} | {v['slope']} | {v['homes']:,} | {v['sold']:.1%} | {v['said']:.1%} | {v['eased']:.1%} | {v['fit_change']} |" for w, v in R["days"].items()] + ["", f"Learned on all six days the slope is {R['slope']}:", "", "| We said | Homes | Sold (95% margin) | Said, on average | Eased |", "|---|---|---|---|---|"] + [f"| {k} | {n:,} | {a:.1%} (±{m:.1%}) | {b:.1%} | {c:.1%} |" for k, (n, a, m, b, c) in R["bands"].items()] + ["", f"Passes: {'yes' if R['passes'] else 'no'}. chance_check.py's 2017 and 2018, not used here, lean the same way: 614 homes over 15%, 17.0% said, 11.9% sold.", "Homes with a notice keep the whole of the notice's effect: only the first model's part is eased.", ""]
    (OUT / "CHANCE_TAIL.md").write_text("\n".join(md)); print("\n".join(md))


def read(when):
    z = np.load(PANEL / f"chance_{when}.npz", allow_pickle=False); d = pd.DataFrame({k: z[k] for k in ("p", "y", "later", "value", "kind", "tenure", "district", "block", "area")}); d["y"] = d.y.astype(float); d["area"] = z["areas"][d.area]
    d["lp"] = logit(np.clip(d.p.astype(float), 1e-6, 1 - 1e-6)); v = by_value(d, d.district); d["london"] = d.area.isin(LONDON).astype(int); d["rank"] = v.rank(pct=True); return d


def ratios(d, e):
    top = e >= np.quantile(e, .75); out = {}
    for n, g in {"value": pd.cut(d["rank"], BANDS["value"], labels=["cheapest tenth", "10 to 25%", "25 to 50%", "50 to 75%", "75 to 90%", "90 to 97%", "97 to 99%", "dearest 1%"]), "chance": pd.cut(pd.Series(e), BANDS["chance"]), "kind": pd.Series(d.kind.map({0: "Detached", 1: "Semi", 2: "Terraced", 3: "Flat"})), "place": pd.Series(np.where(d.london == 1, "London", "Elsewhere"))}.items():
        for w, m in (("all", np.ones(len(d), bool)), ("top", top)):
            t = pd.DataFrame({"g": g[m], "y": d.y[m], "e": e[m]}).groupby("g", observed=True).agg(n=("y", "size"), y=("y", "mean"), e=("e", "mean"), k=("y", "sum")); out[f"{n}_{w}"] = {str(i): [int(r.n), round(r.y * 100, 2), round(r.e * 100, 2), round(r.y / r.e, 3), round(1.96 / np.sqrt(max(r.k, 1)), 3)] for i, r in t.iterrows()}
    return out


def gain(a, b, y, district, block):
    """Sellers found in the best tenth of each district, times random: with `a`, with `b`, and the difference with its 95% range."""
    import local_eval as LE
    from live_check import top_mask
    blk = block.astype(np.int64); G = np.random.default_rng(3).poisson(1.0, (500, LE.N_BLOCKS)).astype(float); base = [np.bincount(blk, v, LE.N_BLOCKS) for v in (y, np.ones(len(y)))]; out = []
    for p in (a, b):
        top = top_mask(p, district).astype(float); S = [np.bincount(blk, v, LE.N_BLOCKS) for v in (y * top, top)]; f = lambda w: ((w @ S[0]) / (w @ S[1])) / ((w @ base[0]) / (w @ base[1])); out.append((float(f(np.ones(LE.N_BLOCKS))), f(G)))                                      # noqa: E731
    d = out[0][1] - out[1][1]; return [round(out[0][0], 4), round(out[1][0], 4), round(out[0][0] - out[1][0], 4), *[round(float(np.percentile(d, q)), 4) for q in (2.5, 97.5)]]


def miss(t):
    """How far a table of ratios is from right, each group weighted by its homes."""
    n = np.array([v[0] for v in t.values()], float); return float((n * np.abs(np.array([v[3] for v in t.values()]) - 1)).sum() / n.sum())


def test():
    """Each step is learned on the days at least two years before and used on 1 October 2021, 2022, 2023 and 2024. It passes if the log loss is lower on
    every one of the four, the average ranking is no lower and no day's range lies wholly below zero, and the miss by kind of home and by value are
    both smaller on average. Of those that pass, the one with the lowest log loss is used."""
    D = {w: read(w) for w in DAYS}; R = {"days": {}, "steps": {}, "summary": {}, "use": None}
    for w, d in D.items():
        R["days"][w] = {"homes": len(d), "said": round(float(d.p.mean()), 5), "sold": round(float(d.y.mean()), 5), **ratios(d, level(d.lp.to_numpy(), d.y.mean()))}
    for w in USED:
        old = pd.concat([D[x].assign(o=logit(level(D[x].lp.to_numpy(), D[x].y.mean()))) for x in DAYS if int(x[:4]) <= int(w[:4]) - 2], ignore_index=True); d = D[w]; now = level(d.lp.to_numpy(), d.y.mean()); L = lambda e: round(float(-(d.y * np.log(e) + (1 - d.y) * np.log(1 - e)).mean()), 6); y, di, bl = d.y.to_numpy(), d.district.to_numpy(), d.block.to_numpy()       # noqa: E731
        r = R["steps"][w] = {"as now": {"log_loss": L(now), **ratios(d, now)}}
        for n, cols in STEPS.items():
            m = lgb.train(PAR, lgb.Dataset(old[cols], old.y, init_score=old.o), ROUNDS); e = level(d.lp.to_numpy() + m.predict(d[cols], raw_score=True), d.y.mean()); r[n] = {"log_loss": L(e), "ranking": gain(e, now, y, di, bl), **ratios(d, e)}
        print(w, "done", flush=True)
    M = lambda n, g: float(np.mean([miss(R["steps"][w][n][g]) for w in USED]))                                       # noqa: E731
    for n in STEPS:
        v = [R["steps"][w][n] for w in USED]; R["summary"][n] = {"log_loss_lower_every_day": all(a["log_loss"] < R["steps"][w]["as now"]["log_loss"] for a, w in zip(v, USED)), "ranking_change": round(float(np.mean([a["ranking"][2] for a in v])), 4), "a_day_clearly_worse": any(a["ranking"][4] < 0 for a in v), "miss_kind": [round(M("as now", "kind_all"), 4), round(M(n, "kind_all"), 4)], "miss_value": [round(M("as now", "value_all"), 4), round(M(n, "value_all"), 4)]}
        q = R["summary"][n]; q["passes"] = bool(q["log_loss_lower_every_day"] and q["ranking_change"] >= 0 and not q["a_day_clearly_worse"] and q["miss_kind"][1] < q["miss_kind"][0] and q["miss_value"][1] < q["miss_value"][0])
    ok = [n for n in STEPS if R["summary"][n]["passes"]]; R["use"] = min(ok, key=lambda n: sum(R["steps"][w][n]["log_loss"] for w in USED)) if ok else None
    json.dump(R, open(OUT / "CHANCE_DAYS.json", "w"), indent=1)
    md = ["# Does the live model's chance match recent sales, and can a small last step put it right?", "", "The deployed model, scored on the tenth of homes never used to fit it, against the sales completing six to eighteen months later. Its overall", "level is judged on its own; the groups below are read with the level set to each day's own. Ratio is sold / said: below 1 we promised too much.", "", "| Scored on | Homes | Said | Sold | Sold / said |", "|---|---|---|---|---|"] + [f"| {w} | {v['homes']:,} | {v['said']:.2%} | {v['sold']:.2%} | {v['sold'] / v['said']:.3f} |" for w, v in R["days"].items()]
    for g, l in (("value_all", "By value, every home"), ("value_top", "By value, the top quarter"), ("kind_all", "By kind of home"), ("place_all", "London and elsewhere"), ("chance_all", "Along the chance itself")):
        md += ["", f"## {l}: ratio as now, by day", "", "| | " + " | ".join(DAYS) + " |", "|---|" + "---|" * len(DAYS)] + [f"| {k} | " + " | ".join(f"{R['days'][w][g][k][3]:.3f} ±{R['days'][w][g][k][4]:.3f}" if k in R["days"][w][g] else "" for w in DAYS) + " |" for k in R["days"][DAYS[-1]][g]]
    md += ["", "## A last step, learned two years back and used on a later day", "", " ".join(x.strip() for x in test.__doc__.split("\n")), "", "| Used on | Step | Log loss | Miss by kind | Miss by value | Ranking, times random (was) | Difference (95% range) |", "|---|---|---|---|---|---|---|"]
    for w in USED:
        for n, v in R["steps"][w].items():
            k = v.get("ranking"); md.append(f"| {w} | {n} | {v['log_loss']:.6f} | {miss(v['kind_all']):.1%} | {miss(v['value_all']):.1%} | " + (f"{k[0]} ({k[1]}) | {k[2]:+.3f} ({k[3]:+.3f} to {k[4]:+.3f}) |" if k else " | |"))
    md += ["", "| Step | Log loss lower every day | Ranking, average change | A day clearly worse | Miss by kind | Miss by value | Passes |", "|---|---|---|---|---|---|---|"] + [f"| {n} | {'yes' if q['log_loss_lower_every_day'] else 'no'} | {q['ranking_change']:+.3f} | {'yes' if q['a_day_clearly_worse'] else 'no'} | {q['miss_kind'][0]:.1%} to {q['miss_kind'][1]:.1%} | {q['miss_value'][0]:.1%} to {q['miss_value'][1]:.1%} | {'yes' if q['passes'] else 'no'} |" for n, q in R["summary"].items()] + ["", f"Used in the live score: {R['use'] or 'none'}.", ""]
    if R["use"]:
        for g, l in (("kind_all", "kind of home"), ("value_all", "value"), ("value_top", "value, the top quarter"), ("place_all", "London and elsewhere"), ("chance_all", "along the chance")):
            md += ["", f"### Ratio with the step, {l}", "", "| | " + " | ".join(USED) + " |", "|---|" + "---|" * len(USED)] + [f"| {k} | " + " | ".join(f"{R['steps'][w][R['use']][g][k][3]:.3f}" if k in R["steps"][w][R["use"]][g] else "" for w in USED) + " |" for k in R["steps"][DAYS[-1]][R["use"]][g]]
    (OUT / "CHANCE_DAYS.md").write_text("\n".join(md) + "\n"); print("\n".join(md))

if __name__ == "__main__":
    {"day": lambda: [day(d) for d in sys.argv[2:]], "test": lambda: test(), "tail": lambda: tail()}[sys.argv[1]]()
