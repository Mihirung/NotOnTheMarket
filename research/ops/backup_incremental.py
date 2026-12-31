#!/usr/bin/env python3
"""Incremental backup to Drive: pack files that are new or changed since the last backup, everything the project has made.
  status              what has changed and is not on Drive yet, by folder
  pack [path ...]     pack changed files (only those under the given paths, when any are given) into pieces of 7 MB, Drive's
                      limit for one upload; writes <stamp>/pieces.txt, one 'sha256:<hex>:<path>' line per piece
  verify <stamp> <saved Drive listing> ...   every piece is on Drive with the right size (search_files results, as saved)
  commit <stamp>      after verify: accept the new state and delete the pieces
Covers research/data, research/outputs, the scratchpad's own files and its folders, all but SCRATCH_NOT. Left out: what is public
or made again in minutes from what is backed up (SKIP). Never packs secrets: planit_run.sh, .epc_token, the Gazette contact,
session transcripts (bk_knowledge.py makes a copy of those with the secrets taken out).
"""
import collections
import glob as _g
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

S = os.environ.get('QM_SCRATCH') or max(_g.glob('/tmp/claude-0/*/*/scratchpad') + _g.glob('/tmp/claude-0/*/scratchpad'), key=os.path.getmtime)
REPO = '/home/user/NotOnTheMarket'
LEDGER = REPO + '/research/data/.bk_ledger.json'; OUT = S + '/bk_out'
ROOTS = ['research/data', 'research/outputs']
# every working folder in the scratchpad but these: the packs themselves, the last restore, and copies of tools
SCRATCH_NOT = {'bk_out', 'restore', 'claude-0', 'share', 'libs', '__pycache__'}
SECRET = {'planit_run.sh', '.epc_token', 'contact.txt', '.bk_ledger.json'}
SKIP = ('research/data/onsud/',                       # ONS UPRN Directory: a public download, then onsud_extract.py
        'research/data/planning/applications.parquet', # made again from planning/raw by planning_link.py
        'research/outputs/site5_live/',               # web/pack.py makes it from site5 and homes_map
        'research/outputs/site5_budget/', '/__pycache__/')
PIECE = 7_000_000; SPARE = 250_000_000                 # stop packing when the disk has less than this left


def scan():
    tracked = set(subprocess.run(['git', 'ls-files'], cwd=REPO, capture_output=True, text=True, check=True).stdout.split('\n')); cur = {}
    def add(p, k):
        if os.path.basename(p) in SECRET or k in tracked or any(x in k for x in SKIP) or not os.path.isfile(p): return
        st = os.stat(p); cur[k] = [st.st_size, st.st_mtime_ns]
    for r in ROOTS:
        for dp, _, fn in os.walk(os.path.join(REPO, r)):
            for f in fn: add(os.path.join(dp, f), os.path.relpath(os.path.join(dp, f), REPO))
    for f in os.listdir(S):
        if not f.endswith('.jsonl') and not f.startswith('.'): add(os.path.join(S, f), 'scratchpad/' + f)
    for d in sorted(x for x in os.listdir(S) if os.path.isdir(os.path.join(S, x)) and x not in SCRATCH_NOT):
        for dp, _, fn in os.walk(os.path.join(S, d)):
            for f in fn: add(os.path.join(dp, f), 'scratchpad/' + os.path.relpath(os.path.join(dp, f), S))
    return cur


def load(): return json.load(open(LEDGER)) if os.path.exists(LEDGER) else {}


def changed(cur, only=()):
    old = load(); return sorted(k for k, v in cur.items() if old.get(k) != v and (not only or any(k == o or k.startswith(o.rstrip('/') + '/') for o in only)))


def status():
    cur = scan(); t = collections.Counter(); n = collections.Counter()
    for k in changed(cur): d = '/'.join(k.split('/')[:3]) if k.count('/') > 2 else os.path.dirname(k); t[d] += cur[k][0]; n[d] += 1
    for d, b in t.most_common(): print(f'{b / 1e6:9.1f} MB in {n[d]:5d} files  {d}')
    print(f'{sum(t.values()) / 1e6:9.1f} MB not on Drive yet')


def pack(only):
    cur = scan(); held = set()
    for f in _g.glob(OUT + '/2*/ledger.json'): held |= set(json.load(open(f)))                      # packed already, waiting for commit
    ch = [k for k in changed(cur, only) if k not in held]
    if not ch: print('NOTHING NEW'); return
    stamp = time.strftime('%Y%m%d_%H%M%S', time.gmtime()); d = os.path.join(OUT, stamp); os.makedirs(d); h = d + '/files.txt'
    with open(h, 'w') as f: f.write('\n'.join(ch) + '\n')
    # paths starting scratchpad/ are taken from the scratchpad's parent folder, the rest from the repository
    a, b = [k for k in ch if not k.startswith('scratchpad/')], [k for k in ch if k.startswith('scratchpad/')]
    open(d + '/a', 'w').write(''.join(k + '\n' for k in a)); open(d + '/b', 'w').write(''.join(k + '\n' for k in b))
    p = subprocess.Popen(f"set -o pipefail; tar -cf - --ignore-failed-read -C '{REPO}' -T '{d}/a' -C '{os.path.dirname(S)}' -T '{d}/b' | zstd -q -T3 -9 -c", shell=True, executable='/bin/bash', stdout=subprocess.PIPE); n = 0; lines = []
    while x := p.stdout.read(PIECE):
        if shutil.disk_usage(OUT).free < SPARE:
            p.kill(); p.wait(); shutil.rmtree(d); sys.exit('NOT PACKED: the disk is nearly full. Upload and commit what is waiting, or give fewer paths')
        n += 1; q = f'{d}/incr_{stamp}.tar.zst.{n:04d}'; open(q, 'wb').write(x); lines.append(f'sha256:{hashlib.sha256(x).hexdigest()}:{q}')
    if p.wait(): sys.exit('PACKING FAILED: nothing recorded')
    open(d + '/pieces.txt', 'w').write('\n'.join(lines) + '\n'); json.dump({k: cur[k] for k in ch}, open(d + '/ledger.json', 'w'))
    print(f'STAMP {stamp}: {len(ch)} files, {sum(cur[k][0] for k in ch) / 1e6:.0f} MB in {n} pieces')


def sizes(d): return {os.path.basename(x.split(':', 2)[2].strip()): os.path.getsize(x.split(':', 2)[2].strip()) for x in open(d + '/pieces.txt') if x.strip()}


def verify(stamp, lists):
    want = sizes(os.path.join(OUT, stamp)); got = {}
    for f in lists:
        t = open(f).read().replace('\\"', '"')
        for m in re.finditer(r'"fileSize":"(\d+)".*?"title":"([^"]+)"', t): got[m.group(2)] = int(m.group(1))
    bad = [k for k, v in want.items() if got.get(k) != v]
    print(f'{stamp}: {len(want) - len(bad)} of {len(want)} pieces on Drive with the right size' + (f'; MISSING OR WRONG: {" ".join(bad[:40])}' if bad else '')); return not bad


def commit(stamp):
    d = os.path.join(OUT, stamp); old = load(); old.update(json.load(open(d + '/ledger.json'))); json.dump(old, open(LEDGER + '.tmp', 'w')); os.replace(LEDGER + '.tmp', LEDGER)
    for f in os.listdir(d): os.remove(os.path.join(d, f))
    os.rmdir(d); print('committed', stamp)


def baseline_before(day):
    """Once, after a restore: files older than the day it was made came from Drive, so they are there already."""
    cut = time.mktime(time.strptime(day, '%Y-%m-%d')) * 1e9; old = load(); add = {k: v for k, v in scan().items() if k not in old and v[1] < cut}; old.update(add); json.dump(old, open(LEDGER, 'w')); print(f'{len(add):,} files from before {day} taken as on Drive')


if __name__ == '__main__':
    c, a = sys.argv[1], sys.argv[2:]
    {'status': status, 'pack': lambda: pack(a), 'verify': lambda: sys.exit(not verify(a[0], a[1:])), 'commit': lambda: commit(a[0]), 'baseline_before': lambda: baseline_before(a[0])}[c]()
