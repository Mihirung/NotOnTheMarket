"""Homes the "homes like these" search covers, real houses only: in every postcode, the likeliest house to sell among the top quarter for its chance of selling within a year, where
we are sure enough which building the address is (home_place.py says at least 0.7; on answers it had not seen, addresses it gave about 0.7 were right 91% of the time and about 0.85, 99%).
Flats are left out. Also every other house we are as sure of, by postcode, so that a person can point at an actual address as their example.
Usage: python alike_sure.py <dir>     writes <dir>/cand.parquet, cand_want.npy (the search) and <dir>/address.parquet (the examples)"""
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import home_address

C = "research/outputs/site5_cache/"; SURE = .7


def main(d):
    t = pq.read_table(C + "home_place.parquet", columns=["key", "uprn", "p", "kind"]); p, k = t["p"].to_numpy(), t["kind"].to_numpy(); i = np.nonzero((p >= SURE) & (k != 2))[0]; h = pd.DataFrame({"key": t["key"].to_numpy()[i], "uprn": t["uprn"].to_numpy()[i].astype("int64"), "p": p[i].astype("float32")}).sort_values("p", ascending=False).drop_duplicates("uprn"); del t, p, k
    sk = pq.read_table(C + "home_uprn.parquet", columns=["key"]).column(0).to_numpy(); o = np.argsort(sk); j = o[np.minimum(np.searchsorted(sk, h.key.to_numpy(), sorter=o), len(sk) - 1)]; ok = sk[j] == h.key.to_numpy(); h, j = h[ok].copy(), j[ok]; assert h.key.dtype == h.uprn.dtype == "int64"
    py = pq.read_table(C + "scored_all.parquet", columns=["p_year"]).column(0).to_numpy(); cut = float(np.quantile(py, .75)); h["p_year"] = py[j]
    for c in ("postcode", "ptype"): h[c] = pq.read_table(C + "scored_all.parquet", columns=[c]).column(0).take(j).to_pandas().astype(str).to_numpy()
    h["value"] = pq.read_table(C + "price.parquet", columns=["price"]).column(0).to_numpy()[j]; h = h[h.ptype != "F"]; h["own"], h["line"] = home_address.find(h.key.to_numpy()); h = h[h.own != ""]; print("houses we are sure of, with an address", len(h), "in postcodes", h.postcode.nunique())
    s = h[h.p_year > cut].copy(); s["n"] = s.groupby("postcode").p_year.transform("size"); print("of them likely to sell", len(s)); s = s.sort_values("p_year", ascending=False).drop_duplicates("postcode").sort_values("uprn").reset_index(drop=True)
    s.to_parquet(d + "/cand.parquet", compression="zstd"); np.save(d + "/cand_want.npy", s.uprn.to_numpy()); h.sort_values("uprn").drop(columns=["p_year", "value"]).to_parquet(d + "/address.parquet", compression="zstd", index=False)
    print(len(s), "homes in the search; quarter above", round(cut, 4), "sureness", s.p.quantile([.1, .5, .9]).round(2).tolist(), "over £1m", int((s.value > 1e6).sum()), "types", s.ptype.value_counts().to_dict())


if __name__ == "__main__": main(sys.argv[1])
