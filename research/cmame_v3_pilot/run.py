"""Independent V3 scalar pilot. Python stdlib only. All tests use Fraction arithmetic.
A = [I; 2I] comes from ramp-and-hold histories with amplitudes 1 and 2.
Not a rerun of V2 FEM data. Run: python run.py
"""
from fractions import Fraction as F
from pathlib import Path
import csv
P=Path(__file__).resolve().parent
TOL=F(1,1000)
GRID=tuple(map(F,['0.1','0.3','0.5','0.7','0.9','1']))
def f_bounds(q,n=100):
    # f(q)=-log(q)/(1-q); exact atanh series with positive remainder bound.
    assert 0<q<=1
    z=(1-q)/(1+q)
    s=F(0); power=F(1)
    for k in range(n):
        s+=power/(2*k+1); power*=z*z
    tail=power/((2*n+1)*(1-z*z))
    return 2*s/(1+q),2*(s+tail)/(1+q)
def moments(q,m=F(1),T=3):return tuple(m*q**i for i in range(T))
def obs(m):return tuple(m)+tuple(2*x for x in m)
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def l1(a):return sum(map(abs,a))
def lower_moment(w,m,support=F(0)):
    # w acts on the second (2I) block: norm-one after scaling.
    return max(F(0),2*(dot(w,m)-support)/l1(w))
def witness_mass(q,m=F(1)):return m*f_bounds(q,300)[1]
def fstr(x):return format(float(x),'.12g') if isinstance(x,F) else str(x)
rows=[]
def add(case,level,lower,cap,detail):
    assert lower>=0
    rows.append(dict(case=case,decision=level,certified_lower=fstr(lower),certified_lower_exact=str(lower),physical_cap=fstr(cap),detail=detail))
# 1. grid witness (exact response, finite physical mass <= cap).
q=F(1,2); m=moments(q); W=F(2); assert q in GRID and witness_mass(q)<=W
add('on_grid','finite-grid compatible',F(0),W,'Exact zero-residual positive witness, q=0.5')
# 2. off-grid witness; polynomial nonpositive on prescribed grid.
q=F(2,5); m=moments(q); W=F(2); a,b=F(3,10),F(1,2); w=(-a*b,a+b,F(-1))
assert all(dot(w,moments(s))<=0 for s in GRID) and witness_mass(q)<=W
L=lower_moment(w,m); assert L>TOL
add('off_grid','grid restriction only',L,W,'Exact physical witness q=0.4; grid dual polynomial separates')
# 3. very rapid mode below grid; linear polynomial nonpositive on grid.
q=F(1,100); m=moments(q); W=F(5); w=(F(1,10),F(-1),F(0))
assert all(dot(w,moments(s))<=0 for s in GRID) and witness_mass(q)<=W
L=lower_moment(w,m); assert L>TOL
add('rapid_mode','grid restriction only',L,W,'Exact physical witness q=0.01; no fastest-rate cutoff')
# 4. stiffness cap: f(q) >= 2/(1+q) >= tangent at q0.
q=F(1,5); m=moments(q); W=F(3,2); b=-2/(1+q)**2; a=2/(1+q)-b*q; w=(a,b,F(0))
assert witness_mass(q)>W
L=lower_moment(w,m,W); assert L>TOL
add('insufficient_stiffness','physical cap restriction',L,W,'Uncapped positive witness; tangent of 2/(1+q) certifies cap rejection')
# 5. signed moments: signed spectrum exactly represents data; no positive spectrum has m1>m0.
m=tuple(-F(1,2)*x+F(3,2)*y for x,y in zip(moments(F(1,5)),moments(F(4,5))))
w=(F(-1),F(1),F(0)); L=lower_moment(w,m); assert L>TOL
add('signed_spectrum','positivity restriction',L,'not needed','Signed two-atom witness; m1-m0>0 excludes all positive spectra')
# 6. architecture: two ramp histories must obey y2=2y1.
m=moments(F(1,2)); y=list(obs(m)); y[3]+=F(3,100); L=abs(y[3]-2*y[0])/3; assert L>TOL
add('nonproportional_response','linear architecture restriction',L,'not needed','Violation of exact amplitude superposition; no linear moment witness')
# 7. uncertain observation: nominal rejection, but allowed data include exact compatible realization.
B=F(3,100); assert max(abs(x-z) for x,z in zip(y,obs(m)))<=B and witness_mass(F(1,2))<=2
add('uncertain_response','optimistic compatibility; robust status mixed',max(F(0),L-B),F(2),'Nominal rejection and allowed exact compatible realization coexist; not robust rejection')
# 8. uncertainty small enough for robust architecture rejection.
B=F(1,200); assert L-B>TOL
add('bounded_small_uncertainty','robust architecture rejection',L-B,'not needed','Uniform perturbation allowance preserves rejection')
with (P/'hierarchy_results.csv').open('w',newline='') as h:
    out=csv.DictWriter(h,fieldnames=rows[0].keys());out.writeheader();out.writerows(rows)
# Minimum physical mass frontier, T=2, A=[I;2I], data m=(1,0.2).
# Exact minimizer m0=1-eps/2, m1=0.2+eps/2, while ratio <=1.
# Jensen: integral f dnu >= m0 f(m1/m0); monotonicity in m0 and m1.
front=[]
for eps in map(F,['0','0.001','0.01','0.025','0.05','0.1','0.2','0.3','0.4','0.6','0.8']):
    m0=1-eps/2; m1=F(1,5)+eps/2; q=m1/m0
    assert 0<q<=1
    lo,hi=f_bounds(q,100); lo*=m0;hi*=m0
    assert hi-lo<F(1,10**20)
    target=obs((F(1),F(1,5))); candidate=obs((m0,m1)); assert max(abs(x-y) for x,y in zip(target,candidate))==eps
    front.append(dict(tolerance=fstr(eps),q=fstr(q),minimum_mass_lower=fstr(lo),minimum_mass_upper=fstr(hi),exact_bound_width=format(float(hi-lo),'.3e'),lower_rational=str(lo),upper_rational=str(hi)))
with (P/'stiffness_frontier.csv').open('w',newline='') as h:
    out=csv.DictWriter(h,fieldnames=front[0].keys());out.writeheader();out.writerows(front)
print(f'{len(rows)} analytic hierarchy checks and {len(front)} stiffness frontier points passed.')
for r in rows:print(r['case'], r['decision'], r['certified_lower'])
for r in front:print('frontier',r['tolerance'],r['minimum_mass_lower'],r['exact_bound_width'])
