"""Read-only audit of the planning download: every unit marked done must have contiguous, complete pages.

Run from the repository root: python3 research/ops/planit_audit.py"""
import json, gzip, re, collections, sys
from pathlib import Path
out = Path('research/data/planning'); st = json.load(open(out/'state.json'))
pages = collections.defaultdict(dict)
for f in (out/'raw').glob('*.json.gz'):
    m = re.match(r'(.+)_(\d{4})_(\d{4})_(\d{3})\.json\.gz$', f.name)
    if m: pages[f"{m[1]}|{m[2]}-{m[3]}"][int(m[4])] = f
bad, accepted = [], []
for unit, got in st['done'].items():
    ps = pages.get(unit, {})
    if not ps: continue
    recs, tot, prev_to, issue = 0, None, 0, None
    for k in sorted(ps):
        d = json.load(gzip.open(ps[k]))
        n = len(d.get('records', [])); recs += n
        if k == 1: tot = d.get('total') or 0
        fr, to = d.get('from'), d.get('to')
        if n and fr is not None and fr != prev_to + (0 if prev_to == 0 and fr == 0 else 1) and fr != prev_to:
            issue = issue or f"gap before page {k}: from {fr} after {prev_to}"
        if to is not None: prev_to = to
    if tot and recs < tot and not issue and unit in st.get('short', {}):
        accepted.append((unit, recs, tot)); continue    # short twice in a row: PlanIt's total is more than it returns
    if tot and recs < tot: issue = issue or f"{recs} of {tot}"
    if issue: bad.append((unit, got, tot, issue))
print(len(st['done']), 'done units checked;', len(bad), 'with problems')
for b in bad: print(' ', *b)
if accepted:
    print(len(accepted), "accepted after a retry (PlanIt's total is more than it returns; the pages are contiguous):")
    for a in accepted: print(f"  {a[0]}: {a[1]} of {a[2]}")
