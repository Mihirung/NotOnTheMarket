"""The order in which planit_fetch.py fetches the councils still to do: most home sales first.

Each council PlanIt lists is matched by name to a current local authority (ONS UPRN Directory names) and
ranked by its sales of 2003 to 2019, the years fetched. Councils formed after 2019 (Somerset, North
Yorkshire, East Suffolk and the like) hold little of those years under their own name, and councils that
match no current authority (the old districts, national parks) sit at the median.

Writes research/data/planning/priority.json, which planit_fetch.py reads if present.

Usage: python planit_priority.py
"""
import json
import re

import pandas as pd

PLAN = "research/data/planning"
EW = {"English Unitary Authority", "Metropolitan Borough", "London Borough", "English District", "Welsh Principal Area",
      "Council District", "National Park", "Other Planning Entity", "Combined Planning Authority"}
NEW = {f"E06{n:06d}" for n in range(58, 70)} | {"E07000244", "E07000245", "E07000246"}


def norm(x):
    x = x.lower()
    x = re.sub(r",\s*(city|county) of$", "", x)
    x = re.sub(r"^(city|county|royal borough) of ", "", x)
    x = re.sub(r"\b(metropolitan|borough|district|city|county|council|royal|unitary|of)\b", " ", x)
    return re.sub(r"[^a-z]+", " ", x).strip()


def main():
    s = json.load(open(f"{PLAN}/state.json"))
    done = {k.split("|")[0] for k in s["done"]}
    tx = pd.read_parquet("research/data/transactions.parquet", columns=["postcode", "year"])
    tx = tx[(tx.year >= 2003) & (tx.year <= 2019)]
    pl = pd.read_parquet("research/data/onsud/postcode_lad.parquet").set_index("postcode").lad
    n = tx.postcode.map(pl).value_counts()
    codes = pd.read_csv("research/data/onsud/lad_names.csv", encoding="utf-8-sig").set_index("LAD25NM").LAD25CD
    lad = {norm(k): (v, codes.get(k, "")) for k, v in n.items()}
    rows = []
    for name, r in s["areas"].items():
        if r.get("area_type") not in EW or name in done:
            continue
        hit = lad.get(norm(name)) or lad.get(norm(r.get("long_name") or ""))
        rows.append((name, None if (not hit or hit[1] in NEW) else hit[0]))
    df = pd.DataFrame(rows, columns=["area", "sales"])
    df["key"] = df.sales.fillna(df.sales.median())
    df = df.sort_values("key", ascending=False, kind="stable")
    json.dump(df.area.tolist(), open(f"{PLAN}/priority.json", "w"), indent=0)
    print(f"{len(df)} councils to fetch; {df.sales.isna().sum()} at the median; first: {', '.join(df.area.head(6))}")


if __name__ == "__main__":
    main()
