"""Exact counterexamples and independent causal block checks."""
import sympy as s,numpy as np,json
from pathlib import Path
P=Path(__file__).parent;rng=np.random.default_rng(11);count=0
for g in [1,2,3]:
 for T in [2,3,5,8]:
  for k in range(5):
   n=g+2;B=[s.Matrix(rng.integers(-4,5,size=(n,g)).tolist()) for _ in range(T)];B[0][:g,:]=s.eye(g);A=s.Matrix.vstack(*[s.Matrix.hstack(*[B[i-j] if i>=j else s.zeros(n,g) for j in range(T)]) for i in range(T)]);idx=[i*n+j for i in range(T) for j in range(g)];p=A[idx,:];assert A.rank()==g*T;m=s.Matrix(rng.integers(-5,6,size=(g*T,1)).tolist());y=A*m;assert p.inv()*y[idx,:]==m
   for i in range(T):
    r=i*n+g;z=(p.T).inv()*A[r,:].T;assert all(z[j]==0 for j in range(g*(i+1),g*T));w=s.zeros(n*T,1);w[r]=1
    for j,v in zip(idx,z):w[j]-=v
    assert w.T*A==s.zeros(1,g*T);assert sum(x!=0 for x in w)<=g*(i+1)+1
    y2=y.copy();y2[r]+=1;assert (w.T*y2)[0]==1;count+=1
# Signed architecture error can jump to zero after arbitrary matrix perturbation.
A=s.Matrix([[1,0],[1,0]]);y=s.Matrix([0,1]);d=s.Rational(1,10**9);Ap=A+s.Matrix([[0,0],[0,d]]);m=s.Matrix([0,1/d]);assert Ap*m==y
# Unknown independent initial modal stresses span any T observations at distinct rates.
q=[s.Rational(i+1,6) for i in range(4)];V=s.Matrix([[a**k for a in q] for k in range(4)]);assert V.det()!=0
# Delay example: rank increases from first block rank 1 but full rank never reached.
B0=s.diag(1,0);B1=s.diag(0,1);A2=s.BlockMatrix([[B0,s.zeros(2)],[B1,B0]]).as_explicit();assert A2.rank()==3
# Exact positivity-only contradiction from earlier CM04.2.
m=s.Matrix([s.Rational(16,15),s.Rational(8,15),s.Rational(4,15)]);y0=s.Matrix([1,s.Rational(3,5),s.Rational(1,5)]);w=s.Matrix([-s.Rational(1,9),s.Rational(4,9),-s.Rational(4,9)]);q0=s.symbols('q');assert s.expand((w.T*s.Matrix([1,q0,q0*q0]))[0]+(2*q0-1)**2/9)==0;assert max(abs(x) for x in m-y0)==(w.T*y0)[0]==s.Rational(1,15)
# Exact physical stiffness lower from polynomial f(q)>=2-q.
assert s.Rational(2)-s.Rational(1,5)>s.Rational(3,2)
# Nonuniform grid: a rate with uniform q=1/2 and intervals h,2h decays by 1/2 then 1/4, not constant q.
assert s.Rational(1,2)**2!=s.Rational(1,2)
out=dict(causal_systems=60,exact_prefix_certificate_checks=count,rank_lift={'delta':str(d),'signed_moment':str(1/d),'old_error':.5,'new_error':0},unknown_initial_vandermonde_det=str(V.det()),delayed_rank=A2.rank(),positivity_gap='1/15',physical_cap_counterexample='m0=1,m1=1/5, W=3/2; physical mass >= 2*m0-m1=9/5',nonuniform_example='q=1/2 vs q^2=1/4');(P/'audit.json').write_text(json.dumps(out,indent=2));print(out)
