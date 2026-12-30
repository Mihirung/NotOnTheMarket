"""Does change at a house, seen between two laser surveys, help say when it sells?

Homes in dense 5 km squares flown twice (survey_change.py), scored by the live model (fitted on sales to 2018) on 1 January of
every year after the second flight that they were still owned, and what happened next: sold within twelve months, or sold six to
eighteen months later (not yet listed on the day). A small second model starts from the live model's figure and may use its two
figures, the years owned and the years since the flight; the same again with the changes, split by who was the owner at the time.
Fitted on four fifths of the 1 km squares and scored on the fifth left out, in turn; ranges resample the 1 km squares.

    python survey_change_test.py <folder with years_held.parquet, c_*.parquet and pos/>

Writes research/outputs/signals/CHANGE.json and .md.
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from micro_test import OUT, PAR, additive, logit

SEEDS, BOOT = (1, 2), 500
SAY = dict(ext="Extension built (8 m² or more)", up="Roof raised or loft built out", shed="New outbuilding", razed="Something knocked down", felled="Tree felled on its own ground", grew="Trees grown up on its own ground",
           felled_near="Trees felled close by", built_near="Building work close by", tall_near="A new tall building close by", razed_near="Demolition close by", ext_street="Neighbours extending", up_street="Neighbours building into the roof",
           lost="View lost", won="View gained", open_lost="An open direction closed off", open_won="A closed direction opened up", any="Any change of its own")
SELF = ("ext", "up", "shed", "razed", "felled", "grew", "any")


def flags(D):
    """Yes or no for each kind of change."""
    F = {"ext": D.ext_m2 >= 8, "up": D.up_m2 >= 6, "shed": D.shed_new_m2 >= 8, "razed": D.razed_m2 >= 8, "felled": D.felled_m2 >= 8, "grew": D.grew_m2 >= 8, "felled_near": D.felled_near_m2 >= 40, "built_near": D.built_near_m2 >= 80, "tall_near": D.tall_near_m2 >= 80,
         "razed_near": D.razed_near_m2 >= 80, "ext_street": D.ext_street >= .25, "up_street": D.up_street >= .25, "lost": D.view_lost >= 1, "won": D.view_won >= 1, "open_lost": D.open_lost >= 2, "open_won": D.open_won >= 2}
    F["any"] = F["ext"] | F["up"] | F["shed"] | F["razed"] | F["felled"]; return pd.DataFrame(F).astype("float32")


def main(folder):
    F = Path(folder); H = pd.read_parquet(F / "years_held.parquet"); C = pd.concat([pd.read_parquet(p) for p in sorted(F.glob("c_*.parquet"))]).drop(columns="square").drop_duplicates("uprn"); xy = pd.concat([pd.read_parquet(F / "pos" / f"{s}.parquet", columns=["uprn", "x", "y"]) for s in H.square.unique()]).drop_duplicates("uprn")
    D = H.merge(C, on="uprn").merge(xy, on="uprn").reset_index(drop=True); q = D.Y.to_numpy("int64") * 12; s = D.sold_ym.to_numpy("int64"); year, late = ((s >= q) & (s < q + 12)).astype(float), ((s >= q + 6) & (s < q + 18)).astype(float); early = (s >= q) & (s < q + 6)
    sq = pd.factorize((D.x // 1000).astype("int64") * 10000 + (D.y // 1000).astype("int64"))[0]; nb = sq.max() + 1; fold = np.random.default_rng(5).permutation(nb)[sq] % 5; g = pd.factorize(D.square + "|" + D.district.astype(str) + "|" + D.Y.astype(str))[0]
    before, after = (D.bought <= np.floor(D.day0)).to_numpy(), (D.bought > D.day1).to_numpy(); since = (D.Y - D.day1).to_numpy(float); own = (D.Y - D.bought).to_numpy(float); W = flags(D); homes = D.key.nunique()
    print(homes, "homes", len(D), "home-years", int(year.sum()), "sold in the year", int(late.sum()), "sold 6 to 18 months on", D.square.nunique(), "squares", nb, "1 km squares; owner through both flights", round(before.mean(), 3), "bought since", round(after.mean(), 3), flush=True)
    R = {"homes": int(homes), "home_years": len(D), "sold": int(year.sum()), "later": int(late.sum()), "squares": int(D.square.nunique()), "flown": [round(float(v), 1) for v in np.nanpercentile(D.day0, [10, 50, 90])] + [round(float(v), 1) for v in np.nanpercentile(D.day1, [10, 50, 90])], "one": {}, "since": {}, "sets": {}}
    rng = np.random.default_rng(3); draw = rng.poisson(1., (BOOT, nb)).astype(float); lg, lg2 = logit(D.model_deploy_late.to_numpy(float)), logit(D.model_deploy.to_numpy(float)); o = np.log1p(own); size = np.log(np.maximum(D.roof_m2.to_numpy(float), 15))
    Yd = np.column_stack([(D.Y == v).to_numpy(float) for v in sorted(D.Y.unique())]); Q = np.column_stack([Yd, lg, lg2, o, o * o, size, size * size]); w = np.zeros(Q.shape[1])

    def fit(y, keep):
        w = np.zeros(Q.shape[1]); w[Yd.shape[1]] = 1; w[:Yd.shape[1]] = logit(np.array([y[keep].mean()]))[0] - np.average(lg[keep])
        for _ in range(9):
            p = 1 / (1 + np.exp(-Q[keep] @ w)); V = p * (1 - p); w += np.linalg.solve((Q[keep] * V[:, None]).T @ Q[keep] + 1e-6 * np.eye(len(w)), Q[keep].T @ (y[keep] - p))
        p = 1 / (1 + np.exp(-Q[keep] @ w)); return p, p * (1 - p)

    def effect(v, y, p, V, keep):
        """Odds of selling for homes with the change against those without, the model's figure, years owned, year and roof size held still."""
        A = Q[keep]; v = v[keep].astype(float); v = v - A @ np.linalg.solve((A * V[:, None]).T @ A + 1e-6 * np.eye(A.shape[1]), (A * V[:, None]).T @ v); num, den = np.bincount(sq[keep], v * (y[keep] - p), nb), np.bincount(sq[keep], v * v * V, nb)
        b = num.sum() / den.sum(); return [round(float(100 * (np.exp(k) - 1)), 1) for k in (b, *np.percentile((draw @ num) / (draw @ den), [2.5, 97.5]))]
    full = np.ones(len(D), bool)
    for nm, y, base in (("year", year, full), ("later", late, ~early)):
        for who, m in (("all", full), ("owner", before), ("previous", after)):
            keep = base & m; p, V = fit(y, keep)
            for c in W:
                R["one"].setdefault(c, {})[f"{nm}_{who}"] = effect(W[c].to_numpy(), y, p, V, keep) + [int(W[c].to_numpy()[keep].sum())]
    keep = before & full; p, V = fit(year, keep)
    for c in ("ext", "up", "felled", "lost", "won", "any"):
        R["since"][c] = {t: effect(W[c].to_numpy() * ((since >= a) & (since < b)), year, p, V, keep) for t, a, b in (("under 2", 0, 2), ("2 to 4", 2, 4), ("over 4", 4, 99))}
    raw = ["ext_m2", "shed_new_m2", "up_m2", "razed_m2", "felled_m2", "grew_m2", "felled_top", "felled_near_m2", "built_near_m2", "tall_near_m2", "razed_near_m2", "view_lost", "view_won", "view_lost_most", "view_won_most", "open_lost", "open_won", "ext_street", "up_street"]
    Z0 = np.column_stack([lg, lg2, own, since, D.Y, size]).astype("float32"); Z1 = np.column_stack([Z0, before, after, D[raw].to_numpy("float32")]).astype("float32"); f = lambda yy, m: yy[m].mean() / yy.mean()                             # noqa: E731
    X = np.column_stack([W.to_numpy()] + [W[c].to_numpy() * before for c in W] + [W[c].to_numpy() * after for c in W]).astype("float32"); rank = lambda v: pd.Series(v + 1e-9 * np.random.default_rng(0).random(len(v))).groupby(g).rank(pct=True, ascending=False).to_numpy() <= .1        # noqa: E731
    for nm, y, base in (("year", year, full), ("later", late, ~early)):
        i = np.flatnonzero(base); yy, b, fo, s1 = y[i], lg[i] + logit(np.array([y[i].mean()]))[0] - logit(np.array([D.model_deploy_late.to_numpy()[i].mean()]))[0], fold[i], sq[i]; S = {("model", 0): lg}
        for n, Z in (("second", Z0), ("change", Z1)):
            for sd in SEEDS:
                v = np.empty(len(D))
                for k in range(5):
                    a = fo != k; m = lgb.train({**PAR, "seed": sd, "min_data_in_leaf": 1500}, lgb.Dataset(Z[i][a], yy[a], init_score=b[a]), 160); t = fold == k; v[t] = lg[t] + m.predict(Z[t], raw_score=True)
                S[n, sd] = v
        A = np.column_stack([np.ones(len(i)), b, o[i], o[i] ** 2, since[i], size[i]]); pl = {"plain": np.empty(len(i)), "plain_change": np.empty(len(i))}
        for k in range(5):
            a = fo != k; pl["plain"][~a] = additive(A, X[i][:, :0], yy, a); pl["plain_change"][~a] = additive(A, X[i], yy, a)
        # every home held that day is ranked, as a mailing would; a later seller is one who had not sold in the first six months
        T = {k: rank(v)[i] if k[0] != "p" else v for k, v in S.items()}
        for n, v in pl.items():
            z = np.full(len(D), -99.); z[i] = v; T[n, 0] = rank(z)[i]
        L = {k: f(yy, m) for k, m in T.items()}; yt, n = np.bincount(s1, yy, nb), np.bincount(s1, minlength=nb).astype(float); lift = {k: ((draw @ np.bincount(s1, yy * m, nb)) / (draw @ np.bincount(s1, m.astype(float), nb))) / ((draw @ yt) / (draw @ n)) for k, m in T.items()}
        mean = lambda n: float(np.mean([L[n, s] for s in SEEDS])); d = np.mean([lift["change", s] - lift["second", s] for s in SEEDS], 0); e = lift["plain_change", 0] - lift["plain", 0]                                      # noqa: E731
        R["sets"][nm] = {"model": round(L["model", 0], 3), "second": round(mean("second"), 3), "change": round(mean("change"), 3), "gain": [round(float(v), 3) for v in (mean("change") - mean("second"), *np.percentile(d, [2.5, 97.5]))],
                         "additive": [round(float(v), 3) for v in (L["plain", 0], L["plain_change", 0], L["plain_change", 0] - L["plain", 0], *np.percentile(e, [2.5, 97.5]))]}; print(nm, json.dumps(R["sets"][nm]), flush=True)
    json.dump(R, open(OUT / "CHANGE.json", "w"), indent=1)
    for c in W:
        print(f"{SAY[c]:42s}", " | ".join(f"{k} {v[0]:+5.1f}% ({v[1]:+.1f} to {v[2]:+.1f}) n={v[3]:,}" for k, v in R["one"][c].items() if k in ("later_all", "later_owner", "later_previous")))
    print(json.dumps(R["since"])); write(R)


def write(R):
    c4 = lambda v: f"{v[0]:+.1f}% ({v[1]:+.1f} to {v[2]:+.1f})"; good = [n for n, v in R["sets"].items() if v["gain"][1] > 0 or v["additive"][3] > 0]                                                             # noqa: E731
    md = ["# CHANGE: what changed at each house between two laser surveys", "", __doc__.split("\n\n")[1].replace("\n", " "), "", f"**Verdict:** {'it finds more sellers and the range is clear of zero for: ' + ', '.join(good) if good else 'not shown to help the ranking: the ranges on the gain include zero, with trees and with a plain additive step'}", "",
          f"{R['homes']:,} homes in {R['squares']} squares, {R['home_years']:,} home-years, {R['sold']:,} sold within the year, {R['later']:,} sold 6 to 18 months on. First flights mostly {R['flown'][0]} to {R['flown'][2]}, second {R['flown'][3]} to {R['flown'][5]}.", "",
          "| Sellers in the best tenth, times random | Live model | Second step | With the changes | Gain | Plain additive step |", "|---|---|---|---|---|---|"]
    md += [f"| {t} | {v['model']:.3f} | {v['second']:.3f} | {v['change']:.3f} | {v['gain'][0]:+.3f} ({v['gain'][1]:+.3f} to {v['gain'][2]:+.3f}) | {v['additive'][2]:+.3f} ({v['additive'][3]:+.3f} to {v['additive'][4]:+.3f}) |" for t, v in (("Sold within the year", R["sets"]["year"]), ("Sold 6 to 18 months on", R["sets"]["later"]))]
    md += ["", "## Each change on its own, on top of the live model", "", "Odds of selling 6 to 18 months on, against homes without the change; the model's figure, years owned, the year and roof size held still.", "", "| Change | Every home | Same owner through both flights | Bought since | Home-years with it |", "|---|---|---|---|---|"]
    md += [f"| {SAY[c]} | {c4(v['later_all'])} | {c4(v['later_owner'])} | {c4(v['later_previous'])} | {v['later_all'][3]:,} |" for c, v in R["one"].items()]
    md += ["", "## How long after", "", "Odds of selling within the year for owners who were there through both flights, by years since the second flight.", "", "| Change | Under 2 years | 2 to 4 | Over 4 |", "|---|---|---|---|"] + [f"| {SAY[c]} | {c4(v['under 2'])} | {c4(v['2 to 4'])} | {c4(v['over 4'])} |" for c, v in R["since"].items()]
    (OUT / "CHANGE.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
