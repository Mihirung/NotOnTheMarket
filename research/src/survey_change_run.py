"""Everything survey_change_test.py needs: the densest towns, their survey years, the change at every home, and the live model's figures.

    python survey_change_run.py squares <folder> [150]     the densest 5 km squares of single-address homes, and their addresses
    python survey_change_run.py years <folder>             which survey years each has (the Environment Agency's own listing)
    python survey_change_run.py fetch <folder> [45]        two flights each, one file at a time; measured, then deleted
    python survey_change_run.py score <folder>             the live model's figure on 1 January of each year since the second flight

The folder holds addresses: keep it out of git. Fetching 45 squares took about an hour and needs 1 GB of disk at any time;
scoring needs most of 16 GB of memory for five minutes.
"""
import collections
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

URL = "https://environment.data.gov.uk/tiles/collections/survey/"; CLIENT = "research-client/1.0"; N = 5000; LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"


def name(e, n):
    a, b = next((i, j) for i in range(25) for j in range(25) if (i % 5) * 5 + j % 5 - 10 == e // 100000 and 19 - (i // 5) * 5 - j // 5 == n // 100000); return LETTERS[a] + LETTERS[b] + f"{e % 100000 // 1000:02d}{n % 100000 // 1000:02d}"


def squares(D, most=150):
    P = pq.ParquetFile("research/data/ew_positions.parquet"); C = collections.Counter(); code = lambda d: (d["x"].to_numpy() // N).astype("int64") * 10000 + (d["y"].to_numpy() // N).astype("int64")                      # noqa: E731
    for i in range(P.num_row_groups):
        d = P.read_row_group(i, columns=["x", "y", "n_uprn"]).to_pandas(); v, c = np.unique(code(d[d.n_uprn == 1]), return_counts=True); C.update(dict(zip(v.tolist(), c.tolist())))
    top = {v: (name(v // 10000 * N, v % 10000 * N), v // 10000 * N, v % 10000 * N, c) for v, c in C.most_common(most)}; json.dump(list(top.values()), open(f"{D}/dense.json", "w")); L = []; os.makedirs(f"{D}/pos", exist_ok=True)
    for i in range(P.num_row_groups):
        d = P.read_row_group(i, columns=["x", "y", "uprn", "n_uprn"]).to_pandas(); k = code(d); m = np.isin(k, list(top)); L.append(d[m].assign(k=k[m]))
    for k, g in pd.concat(L).groupby("k"):
        g.drop(columns="k").to_parquet(f"{D}/pos/{top[k][0]}.parquet")


def years(D):
    from pyproj import Transformer
    T = Transformer.from_crs(27700, 4326, always_xy=True); out = json.load(open(f"{D}/years.json")) if os.path.exists(f"{D}/years.json") else {}
    for t, e, n, c in json.load(open(f"{D}/dense.json")):
        if t in out:
            continue
        ring = [list(T.transform(e + a, n + b)) for a, b in ((100, 100), (4900, 100), (4900, 4900), (100, 4900), (100, 100))]; q = urllib.request.Request(URL + "search", data=json.dumps({"type": "Polygon", "coordinates": [ring]}).encode(), headers={"Content-Type": "application/geo+json", "User-Agent": CLIENT})
        try:
            R = json.load(urllib.request.urlopen(q, timeout=60))["results"]
        except Exception as x:                                                          # noqa: BLE001
            print(t, repr(x)[:80], flush=True); time.sleep(30); continue
        S = sorted({(x["product"]["id"], x["year"]["id"], x["resolution"]["id"]) for x in R if x["tile"]["id"] == t and x["product"]["id"] in ("lidar_tiles_dsm", "national_lidar_programme_first_return_dsm")})
        out[t] = {"homes": c, "files": ["|".join(k) for k in S if float(k[2]) <= 1 and int(k[1]) >= 2008]}; json.dump(out, open(f"{D}/years.json", "w")); time.sleep(2)


def get(t, p, y, r, f):
    for _ in range(4):
        x = subprocess.run(["curl", "-sS", "-L", "--fail", "--max-time", "280", "-A", CLIENT, "-o", f, f"{URL}{p}/{y}/{r}/{t}"], capture_output=True, text=True); time.sleep(3)
        if x.returncode == 0:
            return True
        if os.path.exists(f):
            os.remove(f)
        if "404" in x.stderr:                                                            # listed but not there
            return False
        time.sleep(45)
    return False


def fetch(D, want=45):
    import survey_change as C
    gate, jobs, done = threading.Semaphore(2), [], 0; skip = json.load(open(f"{D}/skipped.json")) if os.path.exists(f"{D}/skipped.json") else {}

    def measure(t):
        x = subprocess.run([sys.executable, "-W", "ignore", C.__file__, f"{D}/work/{t}", t, f"{D}/pos/{t}.parquet", f"{D}/c_{t}.parquet"], capture_output=True, text=True); print((x.stdout or x.stderr[-300:]).strip(), flush=True); shutil.rmtree(f"{D}/work/{t}"); gate.release()
    for t, v in json.load(open(f"{D}/years.json")).items():
        late, early = ([f.split("|") for f in v["files"] if f.startswith(k)] for k in ("national", "lidar"))
        if os.path.exists(f"{D}/c_{t}.parquet"):
            done += 1; continue
        if done >= want:
            break
        e = sorted((f for f in early if len(late) == 1 and int(f[1]) <= int(late[0][1]) - 3), key=lambda f: -int(f[1]))
        if t in skip or not e:
            continue
        gate.acquire(); W = f"{D}/work/{t}"; os.makedirs(W, exist_ok=True); h = pd.read_parquet(f"{D}/pos/{t}.parquet"); h = h[h.n_uprn == 1]; e0, n0 = C.corner(t); r, c = (n0 + N - 1 - h.y).clip(0, N - 1).to_numpy(), (h.x - e0).clip(0, N - 1).to_numpy(); got = np.zeros(len(h), bool)
        while shutil.disk_usage(D).free < 6e8:
            time.sleep(5)
        for p, y, q in e[:4]:
            f = f"{W}/early_{y}.zip"
            if get(t, p, y, q, f):
                a, d = C.dated(f, e0, n0); os.remove(f); g = np.isfinite(a)[r, c]
                if (g & ~got).mean() >= .03:
                    C.keep(f"{W}/early_{y}.npz", a, d); got |= g
            if got.mean() > .85:
                break
        ok = got.mean() >= .3 and all([get(t, f"national_lidar_programme_{p}", late[0][1], "1", f"{W}/{n}.zip") for p, n in (("first_return_dsm", "first"), ("dsm", "last"), ("dtm", "ground"))])
        if not ok:
            skip[t] = round(float(got.mean()), 3); json.dump(skip, open(f"{D}/skipped.json", "w")); shutil.rmtree(W); gate.release(); continue
        j = threading.Thread(target=measure, args=(t,)); j.start(); jobs.append(j); done += 1
    [j.join() for j in jobs]; print("measured", done)


def score(D, to=2025):
    import lightgbm as lgb

    import live_check as LC
    import panel2 as P2
    import signals as SG
    C = pd.concat([pd.read_parquet(p, columns=["uprn", "surveyed", "day1", "square", "roof_m2"]) for p in sorted(glob.glob(f"{D}/c_*.parquet"))]); C = C[(C.surveyed > .9) & (C.roof_m2 >= 15) & np.isfinite(C.day1)].drop_duplicates("uprn")
    u = pd.read_parquet("research/outputs/site5_cache/home_uprn.parquet", columns=["uprn", "key"]); u = u[(u.uprn > 0) & u.uprn.isin(C.uprn)].drop_duplicates("key").merge(C[["uprn", "day1", "square"]], on="uprn"); print("homes surveyed twice", len(C), "tied to sales", len(u), flush=True)
    fams = json.load(open(LC.LAB / "lab_deploy.json"))["families"] + ["EPC"]; P2.set_last_year(2027); panel = P2.Panel(LC.LIVE / "transactions.parquet", verbose=False); look = {f: SG.lookup(f, panel.pc_names) for f in fams if f not in SG.TIME_VARYING and f not in SG.ROW_FAMILIES}
    sp = np.flatnonzero(np.isin(panel.key, u.key.to_numpy())); first = pd.Series(np.ceil(u.day1.to_numpy() + .01), index=u.key); B = {n: lgb.Booster(model_file=str(LC.LAB / f"{n}.txt")) for n in ("model_deploy", "model_deploy_late")}; out = []
    for Y in range(2019, to + 1):
        rows, yrs, _ = panel.expand(sp, y_from=Y, y_to=Y); ok = first.reindex(panel.key[rows]).to_numpy() <= Y; rows, yrs = rows[ok], yrs[ok]
        if not len(rows):
            continue
        end = np.where(panel.sold[rows], panel.end_year[rows].astype("int64") * 12 + panel.month[np.minimum(rows + 1, len(panel.month) - 1)] - 1, 0); d = pd.DataFrame({"key": panel.key[rows], "Y": np.int16(Y), "sold_ym": end, "bought": panel.year[rows], "district": panel.oc[rows]}); r = {n: [] for n in B}
        for a in range(0, len(rows), 150000):
            X = P2.full_features(panel, rows[a:a + 150000], yrs[a:a + 150000], fams, look); [r[n].append(b.predict(X[:, :b.num_feature()], num_threads=4)) for n, b in B.items()]
        out.append(d.assign(**{n: np.concatenate(v).astype("float32") for n, v in r.items()})); print(Y, len(d), "sold in the year", round(float(((end >= Y * 12) & (end < Y * 12 + 12)).mean()), 4), flush=True)
    pd.concat(out).merge(u[["key", "uprn", "square"]], on="key").to_parquet(f"{D}/years_held.parquet")


if __name__ == "__main__":
    {"squares": squares, "years": years, "fetch": fetch, "score": score}[sys.argv[1]](sys.argv[2].rstrip("/"), *map(int, sys.argv[3:]))
