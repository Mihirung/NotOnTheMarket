import json,sys,os,re
import glob as _g
S = os.environ.get('QM_SCRATCH') or max(_g.glob('/tmp/claude-0/*/*/scratchpad') + _g.glob('/tmp/claude-0/*/scratchpad'), key=os.path.getmtime)
src=sys.argv[1]; out=S+'/restore/manifest/all.tsv'
d=json.load(open(src))
rows={}
if os.path.exists(out):
    for l in open(out):
        i,t,s=l.rstrip('\n').split('\t'); rows[t]=(i,s)
n0=len(rows)
for f in d.get('files',[]):
    t=f['title']
    if '.tar.zst.' in t: rows[t]=(f['id'],f.get('fileSize','0'))
with open(out,'w') as fh:
    for t in sorted(rows): fh.write(f"{rows[t][0]}\t{t}\t{rows[t][1]}\n")
print('added',len(rows)-n0,'total',len(rows))
open(S+'/restore/next_token.txt','w').write(d.get('nextPageToken',''))
print('more pages' if d.get('nextPageToken') else 'last page')
