"""PLAN: planning applications at a home and around it, for any homes and years (a row family).

The events are the applications planning_link.py joined to homes (research/data/planning/applications.parquet).
For a home scored on the first of a month, only what was known that day is read: an application counts from
the day it was lodged, and its outcome only once it was decided; until then it is pending.

Columns
  the home, since it was bought (the owner's own applications)
    own_n, own_n_3y            applications lodged since buying, and in the last three years
    own_months                 months since the latest was lodged (blank if none)
    own_approved, own_refused, own_withdrawn
                               decisions of each kind since buying
    last_pending, last_approved, last_refused, last_withdrawn
                               what had become of the latest application by the scoring day
    last_big, last_loft, last_new_home, last_split, last_lawful, last_listed, last_outbuilding, last_minor
                               the kind of job the latest one was for (big: a two-storey, rear, side, wraparound
                               or basement extension; minor: windows, doors, boundaries, trees, alterations)
  the home before it was bought
    before_n                   applications at the home in the ten years before the owner bought it
  around it
    pc_rate_2y                 applications on the postcode in the last two years, per home with a sale record
    sec_new_3y                 applications for new homes or conversions to flats in the postcode sector in
                               the last three years, per thousand homes with a sale record
  coverage
    covered                    1 where the councils fetched so far cover the home's area in the three years
                               before the scoring day (at least three applications matched to homes in its
                               LSOA); the other
                               columns are blank where it is 0, so "no application" is never read into a
                               gap in the data

Councils whose download is still in progress are left out, so a council is either whole or absent. (A new
unitary's older applications come back under the old districts' names, which are kept.)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
APPS = ROOT / "research/data/planning/applications.parquet"
STATE = ROOT / "research/data/planning/state.json"
GEO = ROOT / "research/data/geo_postcode.parquet"
M = 100_000                                  # months per home in a composite key (home * M + month); months run to ~24,400

BIG = ["two_storey", "rear", "side", "wraparound", "basement"]
MINOR = ["windows", "boundary", "trees", "alterations"]
LAST_JOBS = [("big", BIG), ("loft", ["loft"]), ("new_home", ["new_home"]), ("split", ["split"]),
             ("lawful", ["lawful"]), ("listed", ["listed"]), ("outbuilding", ["outbuilding"]), ("minor", MINOR)]
COLS = (["own_n", "own_n_3y", "own_months", "own_approved", "own_refused", "own_withdrawn",
         "last_pending", "last_approved", "last_refused", "last_withdrawn"]
        + [f"last_{k}" for k, _ in LAST_JOBS] + ["before_n", "pc_rate_2y", "sec_new_3y", "covered"])
GROUPS = {"own history": [c for c in COLS if c.startswith(("own_", "last_"))], "before buying": ["before_n"],
          "around": ["pc_rate_2y", "sec_new_3y"]}


def complete_councils(recent=False):
    """PlanIt areas whose every span of years to 2019 has been fetched; with recent, to today."""
    import planit_fetch as PF
    s = json.load(open(STATE))
    return [a for a in PF.england_and_wales(s["areas"]) if all(f"{a}|{y0}-{y1}" in s["done"] for y0, y1 in PF.YEARS + PF.RECENT * recent)]


def incomplete_councils(recent=False):
    """PlanIt areas with some spans fetched and some not (their applications are left out)."""
    import planit_fetch as PF
    s = json.load(open(STATE))
    whole = set(complete_councils(recent)); return [a for a in PF.england_and_wales(s["areas"]) if a not in whole]


def ym_of(d):
    d = pd.to_datetime(d, errors="coerce")
    return np.where(d.isna(), -1, d.dt.year.fillna(0).astype("int64") * 12 + d.dt.month.fillna(1).astype("int64") - 1)


def _count(comp, lo, hi):
    """How many of the sorted composite keys `comp` lie in [lo, hi)."""
    return (np.searchsorted(comp, hi) - np.searchsorted(comp, lo)).astype(np.float32)


class Plans:
    """The applications, indexed by home, postcode and sector, ready to be read off for any homes and months.

    homes_key  the home key of every sale-record home that may be asked about (sorted or not)
    home_pc    each of those homes' postcodes ('AB1 2CD'), to count homes per postcode and sector
    """

    def __init__(self, homes_key, home_pc, say=print, recent=False):
        a = pd.read_parquet(APPS, columns=["area_name", "postcode", "state", "start", "decided", "key", "on_sale_record"]
                            + [f"job_{j}" for _, js in LAST_JOBS for j in js])
        # old districts come back under their own names. Say recent for any day after 2019, or councils still being fetched read as quiet
        keep = ~a.area_name.isin(incomplete_councils(recent)); self.until = 9999 * 12 if recent else 2020 * 12
        say(f"applications: {len(a):,}, of which in councils fetched in full: {int(keep.sum()):,}")
        a = a[keep].reset_index(drop=True)
        a["s"] = ym_of(a.start); a["d"] = ym_of(a.decided)
        a = a[a.s > 0].reset_index(drop=True)
        pc = a.postcode.fillna("").astype(str).str.upper().str.strip()

        # homes and their postcodes
        hk = pd.Series(np.asarray(homes_key)); hp = pd.Series(np.asarray(home_pc)).astype(str).str.upper().str.strip()
        hp = hp.groupby(hk).first()
        pc = pc.to_numpy().astype(str)                              # plain strings: np.isin on objects compares one by one
        self.homes = hp.index.to_numpy(np.int64)                     # sorted unique home keys
        hpv = hp.to_numpy().astype(str)
        self.pcs = np.unique(np.concatenate([hpv, pc]))
        self.pc_homes = np.bincount(np.searchsorted(self.pcs, hpv), minlength=len(self.pcs)).astype(np.float32)
        sec = lambda s: pd.Series(s).str.slice(0, -2).str.strip().to_numpy()   # noqa: E731  'AB1 2CD' -> 'AB1 2'
        self.secs = np.unique(sec(self.pcs))
        self.pc_sec = np.searchsorted(self.secs, sec(self.pcs))
        self.sec_homes = np.bincount(self.pc_sec, weights=self.pc_homes, minlength=len(self.secs)).astype(np.float32)

        # coverage: applications per LSOA per month, read as at least three in the three years before a day
        g = pd.read_parquet(GEO, columns=["postcode", "lsoa"])
        g = g[g.lsoa.notna()]
        lsoa_of = pd.Series(g.lsoa.astype(str).to_numpy(), index=g.postcode.astype(str).str.upper().str.strip())
        lsoa_of = lsoa_of[~lsoa_of.index.duplicated()]
        self.lsoas = np.unique(lsoa_of.to_numpy().astype(str))
        al = lsoa_of.reindex(pc).fillna("").to_numpy().astype(str)
        ok = np.isin(al, self.lsoas) & a.on_sale_record.fillna(False).to_numpy()   # coverage where homes are matched
        self.cov = np.sort(np.searchsorted(self.lsoas, al[ok]).astype(np.int64) * M + a.s.to_numpy()[ok])
        hl = lsoa_of.reindex(self.pcs).fillna("").to_numpy().astype(str)
        self.pc_lsoa = np.where(np.isin(hl, self.lsoas), np.searchsorted(self.lsoas, hl), -1)

        # around: every application with a postcode, by postcode; new homes and conversions by sector
        pi = np.searchsorted(self.pcs, pc); okp = (pi < len(self.pcs)) & (self.pcs[np.minimum(pi, len(self.pcs) - 1)] == pc) & (np.char.str_len(pc) >= 5)
        self.pc_ev = np.sort(pi[okp].astype(np.int64) * M + a.s.to_numpy()[okp])
        dev = (a.job_new_home | a.job_split).to_numpy() & okp
        self.sec_ev = np.sort(self.pc_sec[pi[dev]].astype(np.int64) * M + a.s.to_numpy()[dev])

        # the homes' own applications, in lodging order
        assert a.key.dtype.kind != "f", "home keys read as decimals are rounded and match nothing: make applications.parquet again"
        on = a.on_sale_record.fillna(False).to_numpy() & a.key.notna().to_numpy()
        h = a[on].copy(); h["key"] = h.key.astype("int64")
        hi = np.searchsorted(self.homes, h.key.to_numpy())
        mine = (hi < len(self.homes)) & (self.homes[np.minimum(hi, len(self.homes) - 1)] == h.key.to_numpy())
        h = h[mine].reset_index(drop=True); hi = hi[mine]
        o = np.lexsort((h.s.to_numpy(), hi)); h = h.iloc[o].reset_index(drop=True); hi = hi[o]
        self.own = hi.astype(np.int64) * M + h.s.to_numpy()         # sorted
        self.own_d = h.d.to_numpy()
        self.own_state = h.state.to_numpy().astype(str)
        self.own_job = np.column_stack([h[[f"job_{j}" for j in js]].any(axis=1).to_numpy() for _, js in LAST_JOBS])
        self.dec = {}
        for st in ("approved", "refused", "withdrawn"):
            m = (self.own_state == st) & (self.own_d > 0)
            self.dec[st] = np.sort(hi[m].astype(np.int64) * M + self.own_d[m])
        say(f"own applications on sale-record homes: {len(self.own):,}; postcodes {len(self.pcs):,}; LSOAs {len(self.lsoas):,}")

    def features(self, keys, pcs, bought, t0):
        """PLAN columns for homes `keys` (postcodes `pcs`) bought in month `bought` (year * 12 + month - 1),
        scored on the first of month `t0` (same reckoning). Returns float32 (n, len(COLS))."""
        keys = np.asarray(keys, np.int64); t0 = np.asarray(t0, np.int64); bought = np.asarray(bought, np.int64)
        assert not len(t0) or t0.max() <= self.until, "days after 2019 need Plans(..., recent=True): councils without the later years read as quiet"
        n = len(keys); out = np.full((n, len(COLS)), np.nan, np.float32); c = {k: i for i, k in enumerate(COLS)}
        pcs = pd.Series(np.asarray(pcs)).astype(str).str.upper().str.strip().to_numpy().astype(str)
        pi = np.searchsorted(self.pcs, pcs); pi = np.minimum(pi, len(self.pcs) - 1); pok = self.pcs[pi] == pcs
        li = np.where(pok, self.pc_lsoa[pi], -1)
        cov = (li >= 0) & (_count(self.cov, np.maximum(li, 0) * M + t0 - 36, np.maximum(li, 0) * M + t0) >= 3)
        out[:, c["covered"]] = cov
        if not cov.any():
            return out
        r = np.nonzero(cov)[0]
        hi = np.searchsorted(self.homes, keys[r]); hi = np.minimum(hi, len(self.homes) - 1)
        known = self.homes[hi] == keys[r]
        base = np.where(known, hi, len(self.homes) + 1).astype(np.int64) * M     # an unknown home matches nothing
        b, t = bought[r], t0[r]
        out[r, c["own_n"]] = _count(self.own, base + b, base + t)
        out[r, c["own_n_3y"]] = _count(self.own, base + np.maximum(b, t - 36), base + t)
        out[r, c["before_n"]] = _count(self.own, base + b - 120, base + b)
        for st in ("approved", "refused", "withdrawn"):
            out[r, c[f"own_{st}"]] = _count(self.dec[st], base + b, base + t)
        j = np.searchsorted(self.own, base + t) - 1                  # the latest lodged before the day
        has = (j >= 0) & (out[r, c["own_n"]] > 0)
        jj = j[has]; rr = r[has]
        out[rr, c["own_months"]] = t[has] - self.own[jj] % M
        decided = (self.own_d[jj] > 0) & (self.own_d[jj] < t[has])
        st = np.where(decided, self.own_state[jj], "pending")
        for s_ in ("pending", "approved", "refused", "withdrawn"):
            out[rr, c[f"last_{s_}"]] = st == s_
        for k, (nm, _) in enumerate(LAST_JOBS):
            out[rr, c[f"last_{nm}"]] = self.own_job[jj, k]
        for col in [f"last_{s_}" for s_ in ("pending", "approved", "refused", "withdrawn")] + [f"last_{k}" for k, _ in LAST_JOBS]:
            v = out[r, c[col]]; out[r, c[col]] = np.where(np.isnan(v), 0, v)
        p_ = pi[r].astype(np.int64)
        out[r, c["pc_rate_2y"]] = _count(self.pc_ev, p_ * M + t - 24, p_ * M + t) / np.maximum(self.pc_homes[p_], 1)
        s_ = self.pc_sec[p_].astype(np.int64)
        out[r, c["sec_new_3y"]] = 1000 * _count(self.sec_ev, s_ * M + t - 36, s_ * M + t) / np.maximum(self.sec_homes[s_], 1)
        return out
