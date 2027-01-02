"""How much of an English home's inside can be told from its outside? Homes whose agents described the rooms, on a known house, with the outline, laser and certificate facts.
Usage: python layout_english.py <folder>     reads read.parquet, building.parquet, graphs.json, picked.parquet; writes outputs/signals/LAYOUT_ENGLISH.json (counts and rates only)"""
import json
import os
import re
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

OUT = ["outline", "long", "short", "square", "corners", "wings", "sharing", "share", "gap", "storeys", "height", "depth_m"]; KIND = ["age", "flat", "bungalow", "detached", "semi", "end", "mid"]; SIZE = ["floor", "rooms", "room_size", "floors_deep"]
SETS = {"type and age": KIND, "outside": OUT + KIND, "number of rooms and floor area": ["floor", "rooms", "room_size"], "all": OUT + KIND + SIZE}


def score(X, y, g, seeds=3):
    """Chance that a home with the room is ranked above one without it, for homes sold by agents whose pages the learner never saw (each agent has its own habits of wording)."""
    r = []
    for s in range(seeds):
        p = np.zeros(len(y)); u = np.random.default_rng(s).permutation(g.max() + 1)[g]
        for a, b in GroupKFold(5).split(X, y, u): p[b] = RandomForestClassifier(200, min_samples_leaf=6, max_features=.4, random_state=s, n_jobs=1).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
        r.append(roc_auc_score(y, p))
    return round(float(np.mean(r)), 3)


def graph_facts(G):
    """The same yes or no facts from the layouts read by hand-checked readers, and the doors between kinds of room."""
    L = []
    for i, x in G.items():
        n = [re.sub(r"\d", "", a) for a, _ in x["rooms"]]; f = {a: b for a, b in x["rooms"]}; k = {tuple(sorted(re.sub(r"\d", "", z) for z in l[:2])) for l in x["links"]}; down = {re.sub(r"\d", "", a) for a, b in x["rooms"] if b == 0}
        L.append(dict(i=int(i), full=x["described"] == "full", kind=x["type"], rooms_read=len(n), links_read=len(x["links"]), hall=x["entry"] in ("hall", "porch") or "hall" in n, open_kitchen="kitchen_diner" in n or "open" in {l[2] for l in x["links"] if any("kitchen" in z for z in l[:2])}, dining_room="dining" in n, wc="wc" in n, ensuite="ensuite" in n, utility="utility" in n,
                      two_living=n.count("living") > 1, study="study" in n, conservatory="conservatory" in n, bath_down=bool({"bath", "shower"} & down) and x["floors"] not in (1, None), bed_down="bed" in down and x["floors"] not in (1, None), third_floor=(x["floors"] or 0) >= 3,
                      kitchen_through=("hall", "kitchen") not in k and ("hall", "kitchen_diner") not in k and any(z in k for z in (("kitchen", "living"), ("dining", "kitchen"), ("kitchen_diner", "living"))), stairs_living=("landing", "living") in k))
    return pd.DataFrame(L)


FACTS = ("hall", "open_kitchen", "dining_room", "wc", "ensuite", "utility", "two_living", "study", "conservatory", "bath_down", "bed_down", "third_floor", "kitchen_through", "stairs_living")


def one(j):
    name, y, X, v, g = j; return name, y, dict(n=len(v), share=round(float(v.mean()), 3), **{s: score(X[c].to_numpy(float), v, g) for s, c in SETS.items() if set(c) <= set(X.columns)})


def main(D):
    J = []; sat = pd.read_parquet(D + 'sat.parquet').set_index('uprn') if os.path.exists(D + 'sat.parquet') else None
    if sat is not None: SETS.update({'infrared alone': list(sat.columns), 'outside and infrared': SETS['outside'] + list(sat.columns), 'all and infrared': SETS['all'] + list(sat.columns)}); SETS.update({'outside without height': [c for c in SETS['outside'] if c not in ('storeys', 'height')]})
    b = pd.read_parquet(D + "building.parquet").drop_duplicates("uprn").set_index("uprn"); d = pd.read_parquet(D + "read.parquet"); p = pd.read_parquet(D + "picked.parquet")[["i", "uprn"]]; g = graph_facts(json.load(open(D + "graphs.json"))).merge(p, on="i"); agent = d.drop_duplicates('uprn').set_index('uprn').agent.fillna('?'); R = dict(homes_text=int(len(d)), homes_read=int(len(g)))
    for name, t in (("words", d[d.uprn > 0]), ("read", g[g.full])):
        t = t[t.uprn.isin(b.index)].drop_duplicates("uprn").reset_index(drop=True); X = b.loc[t.uprn, sorted(set(OUT + KIND + SIZE))]; X = (X if sat is None else X.join(sat)).reset_index(drop=True); keep = ~(X.flat.to_numpy() > 0); t, X = t[keep].reset_index(drop=True), X[keep].reset_index(drop=True); grp = pd.factorize(t.uprn.map(agent))[0]; R[name] = dict(homes=int(len(t)))
        for y in FACTS:
            if y not in t: continue
            v = t[y].astype(float); ok = v.notna().to_numpy(); v = v[ok].to_numpy() > 0
            if min(v.sum(), (~v).sum()) >= 15: J.append((name, y, X[ok].fillna(-1), v, pd.factorize(grp[ok])[0]))
    with get_context("fork").Pool(4) as pool:
        for name, y, r in pool.imap_unordered(one, J, chunksize=1): R[name][y] = r; print(name, y, r, flush=True)
    json.dump(R, open("research/outputs/signals/LAYOUT_ENGLISH.json", "w"), indent=1)


if __name__ == "__main__": main(sys.argv[1].rstrip("/") + "/")
