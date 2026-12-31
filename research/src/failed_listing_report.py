"""Writes outputs/signals/FAILED_LISTING.md from the three result files of failed_listing.py and failed_listing_step.py."""
import json
from pathlib import Path

O = Path("research/outputs/signals"); A, B, S = (json.load(open(O / f"FAILED_LISTING{x}.json")) for x in ("", "_OFF", "_STEP")); pc = lambda v: f"{v:.1%}"                # noqa: E731
g = lambda q: f"+{q[0]:.2f} (+{q[1]:.2f} to +{q[2]:.2f})"                                     # noqa: E731
t = [f"""# Homes got ready for sale that did not sell

A listing that comes down unsold is in no open data. The nearest thing we hold is an energy certificate lodged for a sale six months or
more after the owner bought, with no sale after it. {A['homes']:,} homes in a tenth of the postcode districts, on 1 January of 2021 to 2025.
Each home was matched to its property as it could have been on that day, from earlier sales and certificates only; {pc(A['placed'])} could be.

**Verdict:** a clear gain. In the live score from the next weekly refresh, for certificates 12 to 120 months old.

| Latest unused sale certificate | Home-years | Sold within 6 months | Within 12 months | 6 to 18 months on | The live model said (6 to 18) |
|---|---|---|---|---|---|"""]
t += [f"| {k} | {v['home_years']:,} | {pc(v['six'][0])} | {pc(v['year'][0])} | {pc(v['late'][0])} ({pc(v['late'][1])} to {pc(v['late'][2])}) | {pc(v['model'])} |" for k, v in A["bands"].items()]
t += ["""
Under about a year old, many of these homes are still for sale or under offer: that is a sale under way, not a failed one.

## Sellers found in the best tenth of each postcode district, times random

A second model starting from the live one, fitted only on years whose outcome was known two years before. The control has everything but the certificates.

| Homes | Outcome | Live model | With certificates | Gain on the control |
|---|---|---|---|---|"""]
for n, R in (("All", A), ("Without those with a certificate under a year old", B)):
    t += [f"| {n} | {k} | {v['years_ahead']['live']:.2f} | {v['years_ahead']['certificates']:.2f} | {g(v['years_ahead']['gain'])} |" for k, v in R["ranking"].items()]
L = S["lift"]; t += [f"""
Part of the gain over the live model comes from knowing exactly which property more homes are, not only from the certificates' age.

## The step in the live score

It touches only homes with such a certificate 12 to 120 months old; every other score stays as it was. Homes with one under a year old are left alone,
because the score is for homes not yet on the market. Where we are not sure which property a home is, the likeliest one's certificate still counts,
for less: the step reads how sure the match is, how many homes share it, and whether a letting or another certificate came later. That adds 0.009
(0.003 to 0.016) to the version that used only sure matches. {S['what'][0].upper() + S['what'][1:]}.

Sellers in the best tenth: {L['live']:.3f} times random before, {L['with_step']:.3f} after, a gain of +{S['gain'][0]:.3f} (+{S['gain'][1]:.3f} to +{S['gain'][2]:.3f}).

| Certificate lodged | Home-years | Sold 6 to 18 months on | Live model said | With the step |
|---|---|---|---|---|"""]
t += [f"| {k} ago | {v['home_years']:,} | {pc(v['sold'])} | {pc(v['live_said'])} | {pc(v['step_said'])} |" for k, v in S["by_age"].items()]
t += ["""
## What it cannot see

- When a listing came down, its asking price, any price cut, or the agent. No open data has these.
- Failed listings that used a certificate already in date (they last ten years).
- Whether a home with an old certificate is still being marketed.

The addresses behind the matching are licensed for private, non-commercial use and price information only.
"""]
(O / "FAILED_LISTING.md").write_text("\n".join(t))
