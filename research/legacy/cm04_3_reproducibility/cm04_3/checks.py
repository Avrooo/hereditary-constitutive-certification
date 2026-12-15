import numpy as np,json,time
from fractions import Fraction as F
from pathlib import Path
from production import solve
P=Path(__file__).parent
rng=np.random.default_rng(417);rat=0;maxratio=F(0);roundtests=0
for k in range(200):
 g=3;T=5;M=[5]*g;n=8;A=rng.integers(-100,101,(n,g*T));y=rng.integers(-100,101,n);dA=rng.integers(-5,6,A.shape);dy=rng.integers(-5,6,n)
 m=[]
 for j in range(g):
  q=F(int(rng.integers(1,21)),20);mass=F(int(rng.integers(0,51)),10);m.extend(mass*q**i for i in range(T))
 # Per-row bound for perturbation of a residual, all exact.
 for a,b,e,f in zip(A,y,dA,dy):
  dif=abs(F(int(f),1000)-sum(F(int(v),1000)*z for v,z in zip(e,m)))
  bound=F(abs(int(f)),1000)+sum(M[j]*sum(F(abs(int(v)),1000) for v in e[j*T:(j+1)*T]) for j in range(g));assert dif<=bound;maxratio=max(maxratio,dif/bound if bound else 0);rat+=1
 vals=rng.uniform(-1000,1000,100);iv=np.rint(vals*10**10).astype(np.int64)
 for v,w in zip(vals,iv):
  assert abs(F(float(v))-F(int(w),10**10))<=F(1,2*10**10)+F(1,10**12);roundtests+=1
out=[]
# Test exact same minimax objective with root acceleration disabled, forcing certified bisection.
for f in ['fixed_hole_300','fixed_notch_0','field_hole_nonlinear','field_notch_linear']:
 z=np.load(P.parent/'cm04_2'/'data'/f'{f}.npz');a=solve(z['A'],z['y'],root_acceleration=False,maxiter=150,precision=13);a['name']=f;out.append(a);print(f,a['status'],a['gap'],a['fallbacks'],a['seconds'],flush=True)
# Analytical signed-vs-positive moment counterexample; 1/15 exact minimax on [0.05,1].
a=solve(np.eye(3),np.array([1,.6,.2]),M=(5,),maxiter=150,root_acceleration=False,precision=13);print('exact',a['status'],a['lower'],a['upper'],a['fallbacks']);assert F(a['lower_exact'])<=F(1,15)<=F(a['upper_exact']);a['name']='exact_moment_case';out.append(a)
(P/'checks.json').write_text(json.dumps(dict(residual_checks=rat,rounding_checks=roundtests,max_ratio=float(maxratio),fallback_tests=out),indent=2))
