#!/usr/bin/env python3
"""Restore helper. Commands:
  todo <part>                      -> lines "id title" for pieces of <part> not yet staged (empty if part done)
  stage <title> <blob> [<title> <blob> ...] -> move each downloaded blob into pieces/<title>, check size
  unpack <part>                    -> check all pieces, unpack into the repo, delete the pieces, mark done
"""
import os,sys,shutil,subprocess
import glob as _g
S = os.environ.get('QM_SCRATCH') or max(_g.glob('/tmp/claude-0/*/*/scratchpad') + _g.glob('/tmp/claude-0/*/scratchpad'), key=os.path.getmtime)
R=S+'/restore'; P=R+'/pieces'; REPO='/home/user/NotOnTheMarket'
os.makedirs(P,exist_ok=True)
man={}
for l in open(R+'/manifest/all.tsv'):
    i,t,s=l.rstrip('\n').split('\t'); man[t]=(i,int(s))
def pieces(part):
    return sorted((t for t in man if t.rsplit('.tar.zst.',1)[0]==part), key=lambda t:int(t.rsplit('.',1)[1]))
def ok(t):
    f=os.path.join(P,t); return os.path.exists(f) and os.path.getsize(f)==man[t][1]
cmd=sys.argv[1]
if cmd=='todo':
    part=sys.argv[2]
    if os.path.exists(f'{R}/done/{part}'): print('PART ALREADY DONE'); sys.exit()
    ts=pieces(part)
    if not ts: print('UNKNOWN PART'); sys.exit(1)
    left=[t for t in ts if not ok(t)]
    print(f'# {part}: {len(ts)} pieces, {len(left)} to download')
    for t in left: print(man[t][0], t)
elif cmd=='stage':
    a=sys.argv[2:]; bad=0
    for t,b in zip(a[0::2],a[1::2]):
        if t not in man: print('UNKNOWN',t); bad+=1; continue
        if not os.path.exists(b): print('MISSING BLOB',t); bad+=1; continue
        sz=os.path.getsize(b)
        if sz!=man[t][1]: print('WRONG SIZE',t,sz,'expected',man[t][1]); os.remove(b); bad+=1; continue
        shutil.move(b,os.path.join(P,t))
    print(f'staged {len(a)//2-bad}, problems {bad}')
elif cmd=='unpack':
    part=sys.argv[2]
    if os.path.exists(f'{R}/done/{part}'): print('PART ALREADY DONE'); sys.exit()
    ts=pieces(part); left=[t for t in ts if not ok(t)]
    if left: print('NOT READY, missing:',' '.join(left[:20])); sys.exit(1)
    cat=subprocess.Popen(['cat']+[os.path.join(P,t) for t in ts],stdout=subprocess.PIPE)
    z=subprocess.Popen(['zstd','-dc'],stdin=cat.stdout,stdout=subprocess.PIPE,stderr=subprocess.PIPE); cat.stdout.close()
    tar=subprocess.run(['tar','-x','-C',REPO],stdin=z.stdout,capture_output=True); z.stdout.close()
    zerr=z.stderr.read().decode()[-300:]; z.wait(); cat.wait()
    if tar.returncode or z.returncode or cat.returncode:
        print('UNPACK FAILED',part,'tar',tar.returncode,tar.stderr.decode()[-300:],'zstd',z.returncode,zerr); sys.exit(1)
    for t in ts: os.remove(os.path.join(P,t))
    open(f'{R}/done/{part}','w').write('ok\n'); print('UNPACKED',part,len(ts),'pieces')
