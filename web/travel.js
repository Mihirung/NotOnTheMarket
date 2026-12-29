/* ---------- driving times over the real roads ----------
   roads.bin (research/src/export_roads.py) is the road network of England, Wales and the Scottish border, shrunk to the junctions that matter
   without changing any journey time. From a place asked for, the quickest way to everywhere is found in one go. */
let ROADS=null;
const ungz = f => fetch(f).then(r=>{ if(!r.ok) throw new Error(r.status); return new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer(); });
function readRoads(buf){ const B=new Uint8Array(buf); let p=B.indexOf(10); const h=JSON.parse(new TextDecoder().decode(B.subarray(0,p))); p++;
  const {n,e}=h, m=h.sectors.length*3, take=k=>B.subarray(p,p+=k);
  const join=(k,w,T)=>{ const b=take(k*w), o=new T(k); for(let j=0;j<w;j++) for(let i=0,q=j*k;i<k;i++) o[i]|=b[q+i]<<(8*j); return o; };
  const x=join(n,2,Uint16Array), y=join(n,2,Uint16Array), kept=take(n), deg=take(n), step=join(e,4,Int32Array), cost=join(e,2,Uint16Array), at=join(m,4,Int32Array);
  const from=new Int32Array(e), to=new Int32Array(e), first=new Int32Array(n+1); let k=0;
  for(let a=0;a<n;a++) for(let j=0;j<deg[a];j++,k++){ from[k]=a; to[k]=a+step[k]; first[a+1]++; first[to[k]+1]++; }
  for(let a=0;a<n;a++) first[a+1]+=first[a];
  const fill=first.slice(), next=new Int32Array(2*e), mins=new Uint16Array(2*e);
  for(let i=0;i<e;i++){ let q=fill[from[i]]++; next[q]=to[i]; mins[q]=cost[i]; q=fill[to[i]]++; next[q]=from[i]; mins[q]=cost[i]; }
  return {n,x,y,kept,first,next,mins,at,start:h.start,sector:new Map(h.sectors.map((s,i)=>[s,i])),seen:new Map()}; }
function loadRoads(){ return loadRoads.p ||= ungz("roads.bin").then(b=>{ ROADS=readRoads(b); }).catch(()=>{ loadRoads.p=null; }); }
/* latitude and longitude to National Grid metres, good to a few metres */
function toGrid(lat,lon){ const r=Math.PI/180, a=6378137, e2=0.00669438, la=lat*r, lo=lon*r, nu=a/Math.sqrt(1-e2*Math.sin(la)**2);
  let X=nu*Math.cos(la)*Math.cos(lo), Y=nu*Math.cos(la)*Math.sin(lo), Z=nu*(1-e2)*Math.sin(la); const s=1+20.4894e-6, c=r/3600, rx=-0.1502*c, ry=-0.2470*c, rz=-0.8421*c;
  [X,Y,Z]=[-446.448+s*X-rz*Y+ry*Z, 125.157+rz*X+s*Y-rx*Z, -542.060-ry*X+rx*Y+s*Z];
  const A=6377563.396, B=6356256.909, E2=1-B*B/(A*A), P=Math.hypot(X,Y); let f=Math.atan2(Z,P*(1-E2)); for(let i=0;i<4;i++) f=Math.atan2(Z+E2*A/Math.sqrt(1-E2*Math.sin(f)**2)*Math.sin(f),P);
  const l=Math.atan2(Y,X)+2*r, F0=0.9996012717, n=(A-B)/(A+B), f0=49*r, si=Math.sin(f), co=Math.cos(f), t=Math.tan(f), v=A*F0/Math.sqrt(1-E2*si*si), h=A*F0*(1-E2)/(1-E2*si*si)**1.5, z=v/h-1;
  const M=B*F0*((1+n+1.25*n*n+1.25*n**3)*(f-f0)-(3*n+3*n*n+2.625*n**3)*Math.sin(f-f0)*Math.cos(f+f0)+(1.875*n*n+1.875*n**3)*Math.sin(2*(f-f0))*Math.cos(2*(f+f0))-35/24*n**3*Math.sin(3*(f-f0))*Math.cos(3*(f+f0)));
  return [400000+v*co*l+v/6*co**3*(v/h-t*t)*l**3+v/120*co**5*(5-18*t*t+t**4+14*z-58*t*t*z)*l**5,
    M-100000+v/2*si*co*l*l+v/24*si*co**3*(5-t*t+9*z)*l**4+v/720*si*co**5*(61-58*t*t+t**4)*l**6]; }
/* minutes by car from every sector to the place: the average over three points that each stand for a third of its homes */
function driveTimes(lat,lon){ const R=ROADS, id=lat+","+lon; if(R.seen.has(id)) return R.seen.get(id);
  const [E,N]=toGrid(lat,lon), ex=E/20, ny=N/20; let s=-1, best=1e18; for(let i=0;i<R.n;i++) if(R.kept[i]){ const d=(R.x[i]-ex)**2+(R.y[i]-ny)**2; if(d<best){ best=d; s=i; } }
  const far=1e9, D=new Int32Array(R.n).fill(far), {first,next,mins}=R; let K=new Int32Array(1<<17), V=new Int32Array(1<<17), m=1; D[s]=0; K[0]=0; V[0]=s;
  while(m){ const k=K[0], x=V[0]; m--; const lk=K[m], lv=V[m]; let i=0;
    for(;;){ let c=2*i+1; if(c>=m) break; if(c+1<m && K[c+1]<K[c]) c++; if(K[c]>=lk) break; K[i]=K[c]; V[i]=V[c]; i=c; } K[i]=lk; V[i]=lv;
    if(k>D[x]) continue; if(k>24000) break;                                     // four hours is far enough
    for(let j=first[x];j<first[x+1];j++){ const y=next[j], d=k+mins[j]; if(d<D[y]){ D[y]=d; if(m===K.length){ const a=new Int32Array(2*m), b=new Int32Array(2*m); a.set(K); b.set(V); K=a; V=b; }
      let q=m++; while(q){ const u=(q-1)>>1; if(K[u]<=d) break; K[q]=K[u]; V[q]=V[u]; q=u; } K[q]=d; V[q]=y; } } }
  const extra=R.start+Math.sqrt(best)*20/1000*1.3/29*60, out=new Float32Array(R.sector.size);        // to the nearest junction kept, at 18 miles an hour
  for(let i=0;i<out.length;i++){ const a=D[R.at[3*i]], b=D[R.at[3*i+1]], c=D[R.at[3*i+2]]; out[i]=Math.max(a,b,c)>=far?Infinity:(a+b+c)/300+extra; }
  if(R.seen.size>12) R.seen.clear(); R.seen.set(id,out); return out; }

/* ---------- public transport, from the timetables ----------
   pt.bin says where the destinations are; ride/<group>.bin has the minutes to each of them from every postcode sector
   (research/src/transit_times.py). A place asked for takes the destinations around it, and the walk from there. */
let RIDES=null; const RIDE={};
function loadRides(){ return loadRides.p ||= ungz("pt.bin").then(buf=>{ const B=new Uint8Array(buf), p=B.indexOf(10), h=JSON.parse(new TextDecoder().decode(B.subarray(0,p))), m=h.size.reduce((a,b)=>a+b,0), at=(q,i)=>B[p+1+q+i]|(B[p+1+q+m+i]<<8);
    const x=new Float64Array(m), y=new Float64Array(m), group=new Int16Array(m), row=new Int32Array(m); let i=0; h.size.forEach((s,g)=>{ for(let r=0;r<s;r++,i++){ x[i]=at(0,i)*20; y[i]=at(2*m,i)*20; group[i]=g; row[i]=r; } });
    RIDES={x,y,group,row,m,trains:h.trains,n:h.sectors.length,sector:new Map(h.sectors.map((s,i)=>[s,i])),seen:new Map()}; }).catch(()=>{ loadRides.p=null; }); }
const rideGroup = g => RIDE[g] ||= ungz("ride/"+g+".bin").then(b=>{ const B=new Uint8Array(b), n=RIDES.n, o=B.subarray(1); if(B[0]===1) for(let r=0;r<o.length;r+=n) for(let i=1;i<n;i++) o[r+i]=(o[r+i]+o[r+i-1])&255; return o; }).catch(e=>{ delete RIDE[g]; throw e; });
const FOOT = 1.3/80;                                                                   // minutes to walk a metre of straight line
/* minutes by public transport from every sector to the place; resolves when they are in */
function rideTimes(lat,lon){ const R=RIDES, id=lat+","+lon; if(R.seen.has(id)) return Promise.resolve(R.seen.get(id));
  const [E,N]=toGrid(lat,lon), d=Array.from({length:R.m},(_,i)=>[Math.hypot(R.x[i]-E,R.y[i]-N),i]).sort((a,b)=>a[0]-b[0]), pick=d.slice(0,6).filter((v,i)=>i===0||v[0]<=1540);
  return Promise.all(pick.map(([m,i])=>rideGroup(R.group[i]).then(T=>[m,R.row[i],T]))).then(L=>{ const out=new Float32Array(R.n).fill(Infinity);
    for(const [m,r,T] of L){ const w=m*FOOT; for(let i=0;i<R.n;i++){ const t=T[r*R.n+i]; if(t<255 && t+w<out[i]) out[i]=t+w; } }
    if(R.seen.size>12) R.seen.clear(); R.seen.set(id,out); return out; }); }
