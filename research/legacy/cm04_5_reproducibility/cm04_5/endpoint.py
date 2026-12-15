"""Tests of unbounded finite physical rates (q in (0,1]) under actual stiffness cap."""
import numpy as np,json,mpmath as mp
from pathlib import Path
from physical import F,g_bounds,f_bounds,solve
P=Path(__file__).parent;rng=np.random.default_rng(803);mp.mp.dps=75
# verify independently the rational endpoint enclosure against high precision values
checks=[]
for q in [F(1),F(1,2),F(1,20),F(1,10**20)]+[F(str(v)) for v in rng.uniform(1e-6,1.,200)]:
 l,h=f_bounds(q);x=mp.mpf(q.numerator)/q.denominator;z=mp.mpf(1) if q==1 else -mp.log(x)/(1-x);L=mp.mpf(l.numerator)/l.denominator;H=mp.mpf(h.numerator)/h.denominator;assert L<=z<=H;checks.append(float(h-l))
results=[]
for q0 in [F(1,25),F(1,100),F(1,1000),F(1,1000000)]:
 for T in [2,4,8]:
  q=float(q0);G=float(g_bounds(q0)[0]);A=np.eye(T);y=np.array([G*q**k for k in range(T)]);W=[1.005]
  r=solve(A,y,W,tol=1e-7,amin=F(0));s=solve(A,y,W,tol=1e-7);results.append(dict(q=q,T=T,unrestricted=r,restricted=s));print(q,T, 'full',r['status'],r['lower'],r['upper'],r['seconds'],'cutoff',s['status'],s['lower'],s['upper'],flush=True)
(P/'endpoint.json').write_text(json.dumps(dict(log_checks=len(checks),max_enclosure_width=max(checks),results=results),indent=2))
