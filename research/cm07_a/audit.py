"""Independent fixed-probe integration; exact lag envelope and replay of saved bounds."""
from run import *
from solver_progress import support,f_bounds
import itertools
# Independently integrate derivative products using Boole quadrature (degree 5 exact).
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

checked=set();rows=[];replays=[]
for f in sorted(P.glob('cert_*.json')):
 d=json.loads(f.read_text());r=d['row'];n=r['n'];nt=r['nt'];gamma=r['gamma'];lab=r['observations'];z=np.load(P/f'fe_{n}_{nt}_{gamma}.npz');p=[[F(v) for v in a] for a in d['projection']]
 if (n,nt,gamma) not in checked:
  w=direct_weights(n);p2=projected(z['U'],w);assert p==p2
  checked.add((n,nt,gamma))
 ts=[F(1)] if lab=='terminal' else times
 e=W*max(lag_bound(p,nt,int(t*nt),i) for t in ts for i in range(2));base=d['exact'];dl=F(base['discrete_lower']);du=F(base['discrete_upper']);cl=max(F(0),dl-e);cu=du+e
 assert e<=F(base['transfer_error'])
 if lab=='terminal':assert cl<=exact_reference(gamma)<=cu
 # Independent exact feasible witness replay on the unrounded probe matrix and exact target enclosures.
 mat=[[F(v) for v in a] for a in d['matrix']];yb=[[F(v) for v in a] for a in d['target_bounds']];s=d['solver'];atoms=[(F(q),F(w)) for q,w in s['atoms'][0]]
 mass=sum(w*f_bounds(q)[1] for q,w in atoms);assert mass<=W
 mom=[sum(w*q**j for q,w in atoms) for j in range(nt)];pred=[sum(a*b for a,b in zip(row,mom)) for row in mat];up=max(max(abs(t-a),abs(t-b)) for t,(a,b) in zip(pred,yb));assert up<=du
 dual=s['dual'];low=F(0)
 if dual:
  wi=[F(0)]*len(mat)
  for i,w in zip(dual['indices'],dual['w']):wi[i]=F(w,dual['den'])
  assert sum(map(abs,wi))<=1
  coeff=[sum(w*row[j] for w,row in zip(wi,mat)) for j in range(nt)]
  wy=sum(min(w*a,w*b) for w,(a,b) in zip(wi,yb))
  sup,*_=support(coeff,F(1,10**10),[F(i,16) for i in range(17)],limit=2000)
  low=max(F(0),wy-W*sup)
  # alternate enclosure is not required to dominate original bound; interval consistency is required.
  assert low<=up and max(low,dl)<=min(up,du)
  cl=max(F(0),max(low,dl)-e);cu=min(up,du)+e
 if lab=='terminal':assert cl<=exact_reference(gamma)<=cu
 dec=lambda l,u:'compatible' if u<=F(1,10) else 'incompatible' if l>F(1,10) else 'unresolved'
 rows.append({**r,'lag_transfer_error':float(e),'tight_lower':float(cl),'tight_upper':float(cu),'tight_decision':dec(cl,cu),'replay_lower':float(low),'replay_upper':float(up)})
 replays.append({'case':f.stem,'exact_lag_transfer':str(e),'tight_lower':str(cl),'tight_upper':str(cu),'replay_lower':str(low),'replay_upper':str(up),'mass_upper':str(mass)})
print('Exact direct projection checks:',len(checked),'certificate replays:',len(rows))
for lab in ['terminal','four_times']:
 q=[r for r in rows if r['observations']==lab];assert max(r['tight_lower'] for r in q if r['gamma']==20)<=min(r['tight_upper'] for r in q if r['gamma']==20)
 print(lab,[(r['n'],r['nt'],r['gamma'],round(r['lag_transfer_error'],6),round(r['tight_lower'],6),round(r['tight_upper'],6),r['tight_decision']) for r in q])
with open(P/'verified_results.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(P/'verification.json').write_text(json.dumps({'independent_exact_projection_checks':len(checked),'certificate_replays':len(rows),'cases':replays},indent=2))
