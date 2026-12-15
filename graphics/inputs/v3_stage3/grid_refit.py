import json,time
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
from solver import S,upper,f_bounds,g_bounds,evalp,solve
from comparisons import design,verify
P=Path(__file__).parent;old=P.parent/'v3_stage2';ref={d['name'].removesuffix('_true_cap'):d for d in json.loads((old/'cm04_5/continuum_all_rates.json').read_text())}
out=[]
for r in json.loads((P/'comparisons.json').read_text()):
 if r['method']!='sparse_cluster':continue
 start=time.perf_counter();name=r['name'];d=ref[name];z=np.load(old/'cm04_2/data'/f'{name}.npz');A,y=z['A'],z['y'];W=d['caps'];qs=[[F(q) for q,v in z] or [F(1)] for z in r['witness']];T=A.shape[1]//len(W);R=len(y);ai=np.rint(A*S).astype(np.int64);yi=np.rint(y*S).astype(np.int64);B=design(ai/S,qs);N=B.shape[1];M=np.zeros((len(W),N+1));k=0
 for j,q in enumerate(qs):M[j,k:k+len(q)]=1;k+=len(q)
 res=linprog(np.r_[np.zeros(N),1],A_ub=np.vstack([np.c_[B,-np.ones(R)],np.c_[-B,-np.ones(R)],M]),b_ub=np.r_[yi/S,-yi/S,W],bounds=(0,None),method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9});assert res.success
 U,witness=verify(A,y,W,qs,res.x[:-1]);w=np.rint((res.ineqlin.marginals[:R]-res.ineqlin.marginals[R:2*R])*10**12).astype(np.int64);nz=np.flatnonzero(w);den=max(10**12,sum(abs(int(w[i])) for i in nz));p=[F(sum(int(w[i])*int(ai[i,k]) for i in nz),S*den) for k in range(A.shape[1])];wy=F(sum(int(w[i])*int(yi[i]) for i in nz),S*den)
 sup=sum(F(str(W[j]))*max([F(0)]+[max(evalp(p[j*T:(j+1)*T],x)*v for v in g_bounds(x)) for x in q]) for j,q in enumerate(qs));rounding=F(1,S)*(1+T*sum(F(str(w)) for w in W));L=max(F(0),wy-sup-rounding);assert float(L)<=U
 out.append(dict(name=name,kind=r['kind'],lower=float(L),upper=U,gap=U-float(L),all_rate_lower=d['lower'],all_rate_upper=d['upper'],nodes=[[str(q) for q in z] for z in qs],witness=witness,seconds=time.perf_counter()-start));(P/'cluster_refit.json').write_text(json.dumps(out,indent=2));print(name,float(L),U,flush=True)
uniform=[]
for r in json.loads((P/'ablation.json').read_text()):
 if r['mode']!='fixed' or r['status']=='certified':continue
 name=r['name'];d=ref[name];z=np.load(old/'cm04_2/data'/f'{name}.npz');A,y=z['A'],z['y'];W=d['caps']
 for n in [129,257]:
  t=solve(A,y,W,tol=1e-7,mode='fixed',grid_n=n,time_limit=15);uniform.append(dict(name=name,grid_n=n,**t));(P/'uniform.json').write_text(json.dumps(uniform,indent=2));print(name,n,t['status'],t['gap'],flush=True)
  if t['status']=='certified':break
