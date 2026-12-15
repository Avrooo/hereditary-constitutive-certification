from run import *
def direct_weights(n):
 xs=[x*(1-x),x*(1-x)*(x-sp.Rational(1,2))**2]; yy=y*(1-y)
 nodes=[F(i,4) for i in range(5)]; q=[F(i,90) for i in [7,32,12,32,7]]
 def oned(expr,var):
  fun=sp.Poly(expr,var);d=fun.diff();pc=[rat(c) for c in fun.all_coeffs()];dc=[rat(c) for c in d.all_coeffs()]
  def pe(c,z):
   ans=F(0)
   for v in c:ans=ans*z+v
   return ans
  v=[F(0)]*(n+1);dv=v.copy()
  for j in range(n):
   for t,w in zip(nodes,q):
    z=(F(j)+t)/n;a=pe(pc,z);b=pe(dc,z)
    v[j]+=w*(1-t)*a/n;v[j+1]+=w*t*a/n;dv[j]-=w*b;dv[j+1]+=w*b
  return v,dv
 by,dy=oned(yy,y);out=[]
 for expr,a in zip(xs,A):
  bx,dx=oned(expr,x);out.append([(dx[i]*by[j]+bx[i]*dy[j])/a for j in range(n+1) for i in range(n+1)])
 return out

def lag_bound(p,nt,k,i):
 # e(s)=s^2 - interpolant of exact binary nodal probe values; exact extrema on each ramp.
 vals=[]
 for j in range(k):
  l=F(j,nt);r=F(j+1,nt);m=(p[j+1][i]-p[j][i])*nt
  def e(s):return s*s-p[j][i]-m*(s-l)
  vals.extend([e(l),e(r),e(min(r,max(l,m/2)))])
 et=F(k,nt)**2-p[k][i]
 return max(abs(et-min(vals)),abs(et-max(vals)))

checked=set(); results=[]
for path in sorted(P.glob('cert_*.json')):
 d=json.loads(path.read_text());r=d['row'];n,nt,gamma=r['n'],r['nt'],r['gamma'];ts=[F(1)] if r['lab']=='terminal' else times
 p=[[F(v) for v in a] for a in d['projection']];ex={k:F(v) for k,v in d['exact'].items()};mat=[[F(v) for v in a] for a in d['matrix']];yb=[[F(v) for v in a] for a in d['target_bounds']]
 if r['kind']=='forward':
  if (n,nt,gamma) not in checked:
   z=np.load(P/f'fe_{n}_{nt}_{gamma}.npz'); assert projected(z['U'],direct_weights(n))==p;checked.add((n,nt,gamma))
  else: pass
 else:
  # Exact prescribed interpolation independent check: directly integrate product hat derivatives.
  q=direct_weights(n); uv=[F(i,n)*(1-F(i,n))*F(j,n)*(1-F(j,n)) for j in range(n+1) for i in range(n+1)]
  proj=[sum(a*b for a,b in zip(uv,w)) for w in q];assert p==[[F(k,nt)**2*v for v in proj] for k in range(nt+1)]
 assert make_system(p,nt,ts,gamma)[0]==mat
 assert [tuple(v) for v in yb]==([v for t in ts for v in off_targets(t)] if r['kind']=='offgrid' else [v for t in ts for v in targets(t,gamma)])
 # Independently check full exact lag envelope and separate nodal/time allowances.
 lag=W*max(lag_bound(p,nt,int(t*nt),i) for t in ts for i in range(2));assert lag<=ex['node']+ex['temp']
 assert allowances(p,nt,ts)==(ex['node'],ex['temp'])
 # Isolate pure spatial interpolation error, and the remaining forward-to-interpolant error.
 pi=prescribed(n,nt); space=W*max(abs((t*t-pi[int(t*nt)][i])-(F(k,nt)**2-pi[k][i])) for t in ts for i in range(2) for k in range(int(t*nt)+1));coupled=W*max(abs((pi[int(t*nt)][i]-p[int(t*nt)][i])-(pi[k][i]-p[k][i])) for t in ts for i in range(2) for k in range(int(t*nt)+1));assert ex['node']<=space+coupled
 s=d['solver'];atoms=[(F(q),F(w)) for q,w in s['atoms'][0]];mass=sum(w*f_bounds(q)[1] for q,w in atoms);assert mass<=W
 mom=[sum(w*q**j for q,w in atoms) for j in range(nt)];pred=[sum(a*b for a,b in zip(row,mom)) for row in mat];up=max(max(abs(t-a),abs(t-b)) for t,(a,b) in zip(pred,yb));assert up<=ex['du']
 low=F(0);dual=s['dual']
 if dual:
  wi=[F(0)]*len(mat)
  for i,w in zip(dual['indices'],dual['w']):wi[i]=F(w,dual['den'])
  assert sum(map(abs,wi))<=1
  coeff=[sum(w*row[j] for w,row in zip(wi,mat)) for j in range(nt)]; wy=sum(min(w*a,w*b) for w,(a,b) in zip(wi,yb))
  sup,*_=support(coeff,F(1,10**9),[F(i,16) for i in range(17)],limit=1000);low=max(F(0),wy-W*sup)
 assert max(low,ex['dl'])<=min(up,ex['du'])
 assert ex['cl']==max(F(0),ex['dl']-ex['node']-ex['temp']);assert ex['cu']==ex['du']+ex['node']+ex['temp']
 if r['ref'] is not None:
  ref=F(0) if r['kind']=='offgrid' or gamma==0 else exact_reference(gamma);assert ex['cl']<=ref<=ex['cu']
 results.append(dict(key=r['key'],pure_spatial=float(space),coupled_forward=float(coupled),nodal=float(ex['node']),temporal=float(ex['temp']),exact_combined_lag=float(lag),replay_lower=float(low),replay_upper=float(up),physical_mass_upper=float(mass)))
 print('PASS',r['key'],flush=True)
with open(P/'audit.csv','w') as f:w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
(P/'audit_summary.json').write_text(json.dumps(dict(certificate_replays=len(results),independent_forward_histories=len(checked),exact_reference_checks=sum(json.loads(p.read_text())['row']['ref'] is not None for p in P.glob('cert_*.json'))),indent=2))
