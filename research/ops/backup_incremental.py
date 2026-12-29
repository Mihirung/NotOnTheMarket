#!/usr/bin/env python3
"""Nightly incremental backup to Drive: pack files that are new or changed since the last backup.
  baseline            record the current state as backed up (run once after a restore)
  pack                pack changed files into 7 MB pieces; prints one 'sha256:<hex>:<path>' line per piece
  commit <stamp>      after every piece is uploaded: accept the new state and delete the pieces
Never packs secrets: planit_run.sh, .epc_token, transcripts.
"""
import os,sys,json,hashlib,subprocess,time
import glob as _g
S = os.environ.get('QM_SCRATCH') or max(_g.glob('/tmp/claude-0/*/*/scratchpad') + _g.glob('/tmp/claude-0/*/scratchpad'), key=os.path.getmtime)
REPO='/home/user/NotOnTheMarket'
LEDGER=REPO+'/research/data/.bk_ledger.json'; OUT=S+'/bk_out'
ROOTS=['research/data/planning','research/data/gazette','research/data/gazette_bankruptcy','research/data/epc']
SKIP_NAMES={'planit_run.sh','.epc_token','applications.parquet'}   # the last is made again from planning/raw by planning_link.py
PIECE=7_000_000
def scan():
    cur={}
    for r in ROOTS:
        for dp,dn,fn in os.walk(os.path.join(REPO,r)):
            for f in fn:
                p=os.path.join(dp,f); st=os.stat(p); cur[os.path.relpath(p,REPO)]=[st.st_size,st.st_mtime_ns]
    for f in os.listdir(S):
        p=os.path.join(S,f)
        if os.path.isfile(p) and f not in SKIP_NAMES and not f.endswith('.jsonl') and not f.startswith('.'):
            st=os.stat(p); cur['scratchpad/'+f]=[st.st_size,st.st_mtime_ns]
    return cur
def load(): return json.load(open(LEDGER)) if os.path.exists(LEDGER) else {}
cmd=sys.argv[1]
if cmd=='baseline':
    cur=scan(); json.dump(cur,open(LEDGER,'w')); print('baseline:',len(cur),'files')
elif cmd=='pack':
    old=load(); cur=scan(); ch=sorted(k for k,v in cur.items() if old.get(k)!=v)
    if not ch: print('NOTHING NEW'); sys.exit()
    stamp=time.strftime('%Y%m%d_%H%M',time.gmtime()); d=os.path.join(OUT,stamp); os.makedirs(d)
    repo_files=[k for k in ch if not k.startswith('scratchpad/')]; sp=[k[len('scratchpad/'):] for k in ch if k.startswith('scratchpad/')]
    lst=d+'/files.txt'; open(lst,'w').write('\n'.join(repo_files)+'\n' if repo_files else '')
    tarf=d+'/incr.tar'
    subprocess.run(['tar','-cf',tarf,'-C',REPO,'-T',lst],check=True)
    if sp: subprocess.run(['tar','-rf',tarf,'-C',os.path.dirname(S),*['scratchpad/'+f for f in sp]],check=True)
    subprocess.run(['zstd','-q','-6','--rm','-o',tarf+'.zst',tarf],check=True)
    data=open(tarf+'.zst','rb'); n=0; lines=[]
    while True:
        b=data.read(PIECE)
        if not b: break
        n+=1; p=f'{d}/incr_{stamp}.tar.zst.{n:04d}'; open(p,'wb').write(b)
        lines.append(f'sha256:{hashlib.sha256(b).hexdigest()}:{p}')
    os.remove(tarf+'.zst'); json.dump(cur,open(d+'/ledger.json','w'))
    print(f'STAMP {stamp}: {len(ch)} files, {n} pieces'); print('\n'.join(lines))
elif cmd=='commit':
    d=os.path.join(OUT,sys.argv[2]); os.replace(d+'/ledger.json',LEDGER)
    for f in os.listdir(d): os.remove(os.path.join(d,f))
    os.rmdir(d); print('committed',sys.argv[2])
