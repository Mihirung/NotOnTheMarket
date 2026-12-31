"""The third step of listing_archive.py: from each page's text, the asking price, whether the home was for sale, under offer, sold or to let, and whether it says reduced.

Only what stands beside the address is read, because most pages go on to show other homes: the first house price after the main heading
or the address, and the first status within a short way of either. Where the page also gives its price to search engines, the two are
compared, which is the check on the reading.

    python listing_archive_facts.py <folder>       <folder>/facts.parquet; prints how many pages give a price and how often the two agree
"""
import glob
import re
import sys

import numpy as np
import pandas as pd

MONEY = re.compile(r"(?:\u00a3|GBP)\s?(\d{1,3}(?:[,.]\d{3})+|\d{5,8})(?:\.\d\d)?(?!\d)(?!\s*(?:pcm|pw|per (?:month|week|calendar|annum)|p\.?a\b|pppw))")
WORDS = [("let", r"let agreed|let stc|\bto let\b|\bto rent\b|for rent|\bpcm\b|per calendar month|per month|now let\b|tenancy info"),
         ("gone", r"withdrawn|no longer (?:available|on the market)|property not found|off the market|not currently available"),
         ("offer", r"sold stc|sold \(?stc|\bsstc\b|\bstc\b|sold subject|under offer|sale agreed|offer accepted|reserved\b"),
         ("sold", r"\bsold\b(?! as seen| by| with| to | on | in | separately)|completed\b|recently sold"),
         ("sale", r"for sale|offers? (?:over|in|around|from)|in excess of|oieo|oiro|guide price|asking price|fixed price|auction guide|\bavailable\b|new instruction|new to (?:the )?market")]
WORDS = [(n, re.compile("(?i)" + w)) for n, w in WORDS]; CUT = re.compile(r"(?i)price (?:reduction|reduced|drop|change)|\breduced\b(?! (?:rate|vat|headroom|mobility|energy|bill|to clear))|new price|newly reduced|was \u00a3|previously \u00a3"); MENU = re.compile(r"(?i)for sale (?:\| )*(?:property |properties )?(?:to (?:let|rent))|properties for sale|property for sale (?:\| )|for sale by|homes? for sale|houses? for sale|let agreed (?:\| )*sold")


def money(t):
    return [(m.start(), v) for m in MONEY.finditer(t) if 30_000 <= (v := int(re.sub(r"[,.]", "", m.group(1)))) <= 30_000_000]


def facts(r):
    t = r.text; w = re.search(r"[/_-](\d{1,4}[a-z]?)[-_+]([a-z']{3,})", r.url.lower()); h = t.find("\u00a7"); a = re.search(rf"(?i)\b{w[1]}\b[ ,|]+{re.escape(w[2])}", t) if w else None; spots = sorted({p for p in (h, a.start() if a else -1) if p >= 0}) or [0]
    m = money(t); near = [(min(abs(p - s) + (60 if p < s else 0) for s in spots), v) for p, v in m]; near = [x for x in near if x[0] < 1200]; text = min(near)[1] if near else np.nan
    e = [int(float(x)) for x in re.findall(r"(?i)\"(?:price|lowprice)\"\s*:\s*\"?(?:\\u00a3|&pound;|\u00a3|\s)*([\d]{5,8}(?:\.\d+)?)", re.sub(r"(?<=\d),(?=\d{3})", "", r.ld))]; e = [v for v in e if 30_000 <= v <= 30_000_000]; em = money(r.meta); told = e[0] if e else em[0][1] if em else np.nan
    zone = MENU.sub(lambda m: "_" * len(m.group(0)), t); got = {}
    for n, q in WORDS:
        d = [min(abs(x.start() - s) + (100 if x.start() < s else 0) for s in spots) for x in q.finditer(zone)]; got[n] = min(d) if d else 9999
    meta = r.meta + " " + r.alt; said = next((n for n in ("let", "gone", "offer", "sold") if WORDS[[k for k, _ in WORDS].index(n)][1].search(MENU.sub(" ", r.meta[:400]) if n != "sold" else r.meta[:120])), ""); first = min(got, key=got.get); kind = first if got[first] < 700 else ""
    if kind == "sale" and got["offer"] < min(500, got["sale"] + 250):
        kind = "offer"                                                                              # "offers over £x ... under offer" beside each other
    if kind in ("sale", "") and got["sold"] < min(200, got["sale"] + 120):
        kind = "sold"
    kind = said or ("offer" if re.search(r"(?i)stc|under offer|sale agreed", r.alt) else kind); cut = any(min(abs(x.start() - s) for s in spots) < 500 for x in CUT.finditer(t))
    return text, told, kind, cut, bool(m)


def main(D):
    P = pd.read_parquet(f"{D}/plan.parquet"); T = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{D}/text/*.parquet"))]).set_index("row"); X = P.join(T, how="inner"); X = X[X.status == 200]; f = [facts(r) for r in X.itertuples()]
    X["ask"], X["told"], X["kind"], X["says_cut"], X["any"] = zip(*f); X["let_url"] = X["let"]; both = X.ask.notna() & X.told.notna(); same = (X.ask / X.told - 1).abs() < .005; print(f"{len(X):,} pages; a price on {X.ask.notna().mean():.0%}, given to search engines on {X.told.notna().mean():.0%}; where both, the same on {same[both].mean():.1%} of {both.sum():,}"); print(X.kind.replace("", "none").value_counts().to_dict(), "says reduced", int(X.says_cut.sum()))
    X["price"] = np.where(both & ~same, np.nan, X.ask.fillna(X.told)); X.drop(columns=["meta", "ld", "alt", "text"]).to_parquet(f"{D}/facts.parquet", index=False); return X


if __name__ == "__main__":
    main(sys.argv[1])
