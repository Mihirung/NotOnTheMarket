"""Does planting seen from space (flora.py, per postcode) say anything about price or the time of sale that we do not already have? The tests, squares, seeds and placebo of scene_test.py,
with planting in place of the view vectors. The placebo is the planting of another home in the same postcode district: it carries the area, not the garden.
Usage: PYTHONPATH=research/src python research/src/planting_test.py price|timing <dir>     -> outputs/signals/PLANTING_PRICE.json, PLANTING_LATE.json"""
import json
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import scene_test as T


def planting(pc): return pd.read_parquet(T.SIG.format("planting")).drop_duplicates("postcode").set_index("postcode").reindex(pc).to_numpy(np.float32)


def price(d, n=400_000):
    s = T.sales(d, n); Z = planting(s.postcode); g = pd.factorize(s.postcode.str.split(" ").str[0])[0]; s["t"] = pd.factorize(s.ptype.astype(str))[0]; s["new"], s["lease"] = s.is_new.astype(float), s.leasehold.astype(float); cols = [c for c in s.columns if c not in ("key", "uprn", "price", "ptype", "is_new", "leasehold", "postcode")]
    B = s[cols].to_numpy(np.float32); print(len(s), "sales; planting known", round(float(np.isfinite(Z[:, 0]).mean()), 3), flush=True); r = T.compare(s, {"facts we hold": B, "another home's view": np.hstack([B, T.shuffle(Z, g)]), "own view": np.hstack([B, Z])}, np.log(s.price.to_numpy(float)), 250)
    (T.OUT / "PLANTING_PRICE.json").write_text(json.dumps({"sales": len(s), **{k.replace("view", "planting"): v for k, v in r.items()}}, indent=1))


def timing(d):
    real = pd.read_parquet; T.vectors = lambda d, u: np.full((len(u), 24), np.nan, np.float32); T.SIG = "research/data/signals/{}_postcode.parquet"; T.pd.read_parquet = lambda f, *a, **k: real(str(f).replace("scene_postcode", "planting_postcode"), *a, **k); write = T.OUT
    class Out:
        def __truediv__(self, n): return write / n.replace("SCENE", "PLANTING")
    T.OUT = Out(); T.timing(d)


if __name__ == "__main__": {"price": price, "timing": timing}[sys.argv[1]](sys.argv[2])
