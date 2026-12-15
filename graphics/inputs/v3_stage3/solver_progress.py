"""Physical stiffness cap solver. Exact rational dual/witness on rounded arrays; no reliance on log floating point."""
import numpy as np, sys, time, json, heapq, math
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache
from scipy.optimize import linprog
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'v3_stage2'/'cm04_3'))
from production import upper,S
X=10**12; Z=10**24; a=F(1,20); b=F(1)
def ceildiv(x,y):return -(-x//y)
@lru_cache(maxsize=200000)
def direct_f_bounds(q):
    # f(q)=2/(1+q) sum_{k>=0} z^(2k)/(2k+1), z=(1-q)/(1+q).
    z=((1-q)/(1+q))**2; zl=(z.numerator*Z)//z.denominator; zh=ceildiv(z.numerator*Z,z.denominator)
    pl=ph=Z; sl=sh=0
    for k in range(40):
        sl+=pl//(2*k+1);sh+=ceildiv(ph,2*k+1)
        pl=pl*zl//Z;ph=ceildiv(ph*zh,Z)
    tail=F(ph,81*(Z-zh)); fac=2/(1+q)
    return fac*F(sl,Z),fac*(F(sh,Z)+tail)
@lru_cache(maxsize=200000)
def f_bounds(q):
    assert 0<q<=1
    if q>=F(1,2):return direct_f_bounds(q)
    v=q;k=0
    while v<F(1,2):v*=2;k+=1
    l,h=direct_f_bounds(v);l2,h2=direct_f_bounds(F(1,2))
    return ((1-v)*l+k*l2/2)/(1-q),((1-v)*h+k*h2/2)/(1-q)
def g_bounds(q):
    if q==0:return F(0),F(0)
    lo,hi=f_bounds(q);return 1/hi,1/lo
def evalp(p,q):
    v=F(0)
    for c in reversed(p):v=v*q+c
    return v
def support(p,eta,nodes,amin=F(0),limit=1000,details=False):
    # g(q)=int_0^1 q^s ds, g<=1, |g'|<=1/(2q), |g''|<=1/(6q^2).
    # On interval [l,r], abs((p*g)'') <= sum|p''|r^k + sum|p'|r^k/l + sum|p|r^k/(6l^2).
    pv={};best=F(0);arg=b;heap=[];cnt=0
    def at(q):
        nonlocal best,arg
        if q not in pv:
            v=evalp(p,q);gl,gh=g_bounds(q);pv[q]=(min(v*gl,v*gh),max(v*gl,v*gh))
        l,u=pv[q]
        if l>best:best=l;arg=q
        return u
    def push(l,r):
        nonlocal cnt
        h=r-l;pl,pr=at(l),at(r)
        if l==0:
            # g is increasing and g(0)=0; bound p on [0,r] using positive monomial terms.
            pmax=p[0]+sum(max(F(0),c)*r**k for k,c in enumerate(p) if k)
            ub=max(F(0),pmax)*g_bounds(r)[1]
            cnt+=1;heapq.heappush(heap,(-ub,cnt,l,r));return
        # absolute polynomial derivative bounds, locally tightened by r powers
        # Evaluate once in Horner form.
        v0=v1=v2=F(0)
        for k in reversed(range(len(p))):
            v0=v0*r+abs(p[k])
            if k>=1:v1=v1*r+k*abs(p[k])
            if k>=2:v2=v2*r+k*(k-1)*abs(p[k])
        C=v2+v1/l+v0/(6*l*l)
        ub=max(pl,pr)+C*h*h/8
        # A second, sign-aware envelope is cheap and avoids refining negative polynomials.
        pmax=max(evalp(p,l),evalp(p,r))+v2*h*h/8
        ub=min(ub,max(F(0),pmax)*g_bounds(r)[1])
        cnt+=1;heapq.heappush(heap,(-ub,cnt,l,r))
    ns=sorted(set(nodes)|{amin,b});
    for l,r in zip(ns[:-1],ns[1:]):push(l,r)
    original_worst=heap[0][2:] if heap else (F(0),F(1))
    splits=0
    while heap and -heap[0][0]>best+eta and splits<limit:
        _,_,l,r=heapq.heappop(heap);m=(l+r)/2;push(l,m);push(m,r);splits+=1
    result=(max(best,-heap[0][0] if heap else best),best,arg,splits)
    return result+(original_worst,) if details else result

def solve(A,y,W,tol=1e-7,maxiter=100,mode='joint',amin=F(0),time_limit=None,force_bisect=False,grid_n=9,seed=None,allgrid=False):
    start=time.perf_counter();W=list(map(lambda x:F(str(x)),W));g=len(W);R,C=A.shape;T=C//g;assert C==T*g and min(W)>0
    ai=np.rint(A*S).astype('int64');yi=np.rint(y*S).astype('int64');assert max(abs(A).max(),abs(y).max())<=1000
    A=ai/S;y=yi/S
    qs=[[a+(b-a)*F(i,grid_n-1) for i in range(grid_n)] for j in W]; qs=[[F(i,grid_n) for i in range(1,grid_n+1)] for j in W] if allgrid else qs; qs=[sorted(set(q)|{F(x) for x in z if F(x)>0}) for q,z in zip(qs,seed)] if seed is not None else qs; ix=np.arange(R) if mode in ('full','fixed') else np.sort(np.argsort(np.linalg.norm(A,axis=1)+abs(y))[-min(12,R):]);bestL=F(0);bestU=F(max(abs(int(v)) for v in yi),S);bestat=[[] for _ in W];bestdual=None;hist=[];status='limit';target=F(str(tol));rounding=F(1,S)*(1+T*sum(W));eta=target/(100*sum(W))
    for it in range(maxiter):
        if time_limit is not None and hist and time.perf_counter()-start>time_limit:status='time_limit';break
        B=np.hstack([A[ix,j*T:(j+1)*T]@(np.array(list(map(float,q)))[None,:]**np.arange(T)[:,None]) for j,q in enumerate(qs)]);n=B.shape[1];h=len(ix);mass=np.zeros((g,n+1));j0=0
        for j,q in enumerate(qs):mass[j,j0:j0+len(q)]=[float(f_bounds(x)[1]) for x in q];j0+=len(q)
        res=linprog(np.r_[np.zeros(n),1],A_ub=np.vstack([np.c_[B,-np.ones(h)],np.c_[-B,-np.ones(h)],mass]),b_ub=np.r_[y[ix],-y[ix],list(map(float,W))],bounds=(0,None),method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        if not res.success:status='master_failure';break
        at=[];j0=0
        for j,q in enumerate(qs):
            v=[max(0,int(np.floor(z*X))) for z in res.x[j0:j0+len(q)]];j0+=len(q);cost=sum(F(w,X)*f_bounds(x)[1] for x,w in zip(q,v));scale=min(F(1),W[j]/cost) if cost else F(1);v=[int(w*scale) for w in v];at.append([(x,F(w,X)) for x,w in zip(q,v) if w]);assert sum(w*f_bounds(x)[1] for x,w in at[-1])<=W[j]
        m=[sum((w*q**k for q,w in v),F(0)) for v in at for k in range(T)];u,err=upper(ai,yi,m);us,_=upper(ai[ix],yi[ix],m)
        w=np.rint((res.ineqlin.marginals[:h]-res.ineqlin.marginals[h:2*h])*X).astype(np.int64);den=max(X,sum(abs(int(z)) for z in w));cd=S*den
        coeff=[F(sum(int(v)*int(z) for v,z in zip(w,ai[ix,k]) if v),cd) for k in range(C)];wy=F(sum(int(v)*int(z) for v,z in zip(w,yi[ix])),cd)
        su=F(0);sg=F(0);sgupper=F(0);candidates=[];defects=[];splits=0;intervals=[];improvements=[]
        for j,q in enumerate(qs):
            p=coeff[j*T:(j+1)*T]; ub,lb,arg,ns,interval=support(p,eta,q,amin,details=True);splits+=ns;intervals.append(interval)
            # restricted support lower bound: each q uses rational lower g so conservative decomposition
            vg=max([F(0)]+[min(evalp(p,x)*z for z in g_bounds(x)) for x in q]);su+=W[j]*ub;sg+=W[j]*vg;sgupper+=W[j]*max([F(0)]+[max(evalp(p,x)*z for z in g_bounds(x)) for x in q]);defects.append(W[j]*(ub-vg));candidates.append(arg);improvements.append(W[j]*(lb-max([F(0)]+[max(evalp(p,x)*z for z in g_bounds(x)) for x in q])))
        l=max(F(0),wy-su);assert l<=u
        if l>bestL:bestL=l;bestdual=dict(indices=ix.tolist(),w=w.tolist(),den=den,support_upper=str(su),nodes=[[str(x) for x in z] for z in qs])
        if u<bestU:bestU=u;bestat=at
        hist.append(dict(rows=len(ix),rates=sum(map(len,qs)),gap=float(bestU-bestL),spectral_splits=splits,action='',row_defect=float(max(F(0),u-us)),master_gap=float(max(F(0),us-wy+sgupper)),spectral_defect=float(su-sg)))
        if bestU-bestL+2*rounding<=target:status='certified';break
        if mode in ('joint','row_only') and u-us>target/4 and len(ix)<R:
            unseen=np.setdiff1d(np.arange(R),ix);ix=np.union1d(ix,unseen[np.argsort(err[unseen])[-min(8,len(unseen)):]]).astype(int);hist[-1]['action']='rows';continue
        if mode in ('fixed','row_only'):status='fixed_grid_gap';break
        if us-wy+sgupper>target/4:status='unresolved_master';break
        j=max(range(g),key=defects.__getitem__);q=candidates[j]
        if not force_bisect and q>0 and q not in qs[j] and improvements[j]>target/(12*g):
            qs[j]=sorted(qs[j]+[q]);hist[-1]['action']='rate'
        else:
            l,r=intervals[j];mid=(l+r)/2
            if mid<=0 or mid in qs[j]:status='unresolved_precision';break
            qs[j]=sorted(qs[j]+[mid]);hist[-1]['action']='safeguarded_bisection'
    return dict(status=status,lower=float(max(0,bestL-rounding)),upper=float(bestU+rounding),gap=float(bestU-bestL+2*rounding),rounded_lower=str(bestL),rounded_upper=str(bestU),rounding=str(rounding),seconds=time.perf_counter()-start,iterations=len(hist),rows=hist[-1]['rows'],rates=hist[-1]['rates'],history=hist,atoms=[[(str(q),str(w)) for q,w in v] for v in bestat],dual=bestdual,physical_mass_upper=[float(sum(w*f_bounds(q)[1] for q,w in v)) for v in bestat],caps=list(map(float,W)),support_lower=str(amin))
