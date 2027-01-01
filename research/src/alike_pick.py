"""Which homes the "homes like these" search covers: in every postcode, the likeliest home to sell among the top quarter for its chance of selling within a year (the live score, which is
for homes not yet on the market), where the property is known for certain.
Usage: python alike_pick.py <dir>     writes <dir>/cand.parquet (by property number) and cand_want.npy"""
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import home_address

C = "research/outputs/site5_cache/"

if __name__ == "__main__":
    d = sys.argv[1]; s = pq.read_table(C + "scored_all.parquet", columns=["p_year"]).to_pandas(); s["uprn"] = pq.read_table(C + "home_uprn.parquet", columns=["uprn"]).column(0).to_numpy(); cut = float(s.p_year.quantile(.75)); tenth = float(s.p_year.quantile(.9)); k = np.nonzero((s.p_year > cut) & (s.uprn > 0))[0]; s = s.iloc[k].copy(); s["row"] = k
    for c in ("postcode", "ptype"): s[c] = pq.read_table(C + "scored_all.parquet", columns=[c]).column(0).take(k).to_pandas().astype(str).to_numpy()
    s["value"] = pq.read_table(C + "price.parquet", columns=["price"]).column(0).to_numpy()[k]; g = s.groupby("postcode").p_year; s["n"] = g.transform("size"); s = s.sort_values("p_year", ascending=False).drop_duplicates("postcode"); s["key"] = pq.read_table(C + "home_uprn.parquet", columns=["key"]).column(0).to_numpy()[s.row.to_numpy()]; s = s.sort_values("uprn").drop_duplicates("uprn").reset_index(drop=True)
    s["own"], s["line"] = home_address.find(s.key.to_numpy()); s["uprn"] = s.uprn.astype("int64"); s.drop(columns=["row"]).to_parquet(d + "/cand.parquet", compression="zstd"); np.save(d + "/cand_want.npy", s.uprn.to_numpy()); print(len(s), "homes; quarter above", round(cut, 4), "tenth above", round(tenth, 4), "in the tenth", int((s.p_year > tenth).sum()), "with an address", round((s.own != "").mean(), 4), "over £1m", int((s.value > 1e6).sum()), "types", s.ptype.value_counts().to_dict())
