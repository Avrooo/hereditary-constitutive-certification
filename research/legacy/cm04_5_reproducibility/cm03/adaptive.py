import numpy as np
from scipy.optimize import linprog
from fractions import Fraction as Q
from math import comb
from time import perf_counter
from heapq import heappush, heappop
S=10**10; X=10**10; D=10**6; A0=D//20

def bernstein_max(c,tol=1e-9):
    n=len(c)-1; a=Q(1,20); h=1-a
    power=[sum(c[j]*comb(j,k)*a**(j-k)*h**k for j in range(k,n+1)) for k in range(n+1)]
    b=[sum(power[k]*Q(comb(i,k),comb(n,k)) for k in range(i+1)) for i in range(n+1)]
    best=max(b[0],b[-1]); heap=[]; serial=0
    heappush(heap,(-max(b),serial,b)); tolerance=Q(str(tol)); splits=0
    while heap and -heap[0][0]>best+tolerance and splits<2000:
        _,_,v=heappop(heap); left=[v[0]];right=[v[-1]]
        while len(v)>1:
            v=[(v[i]+v[i+1])/2 for i in range(len(v)-1)];left.append(v[0]);right.append(v[-1])
        right.reverse();best=max(best,left[-1]);splits+=1
        for branch in [left,right]:
            if max(branch)>best:
                serial+=1;heappush(heap,(-max(branch),serial,branch))
    return max(best,-heap[0][0] if heap else best),splits

def solve(A,y,M=5,tol=1e-7,grid=None,budget=None,maxiter=25):
    start=perf_counter(); ai=np.rint(np.asarray(A)*S).astype(np.int64);yi=np.rint(np.asarray(y)*S).astype(np.int64)
    A=ai.astype(float)/S;y=yi.astype(float)/S;r,c=A.shape;d=c//2-1
    if budget is None: budget=np.zeros(r)
    bi=np.ceil(np.maximum(0,budget)*S).astype(np.int64);b=bi/S
    ns=9 if grid is None else grid
    qs=list(np.rint(np.linspace(A0,D,ns)).astype(int)); history=[];lp_time=0;verify_time=0
    bestL=Q(0);bestU=None;dual=None;atoms=None
    for it in range(maxiter if grid is None else 1):
        n=len(qs);q=np.array(qs)/D;V=q[None,:]**np.arange(d+1)[:,None];B=np.hstack([A[:,:d+1]@V,A[:,d+1:]@V]);
        C=np.vstack([np.column_stack([B,-np.ones(r)]),np.column_stack([-B,-np.ones(r)]),np.r_[np.ones(n),np.zeros(n),0],np.r_[np.zeros(n),np.ones(n),0]])
        t=perf_counter();res=linprog(np.r_[np.zeros(2*n),1],A_ub=C,b_ub=np.r_[y+b,-y+b,M,M],bounds=(0,None),method='highs',options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9});lp_time+=perf_counter()-t
        if not res.success:raise RuntimeError(res.message)
        t=perf_counter();xs=[max(0,int(np.floor(v*X))) for v in res.x[:-1]]
        for g in range(2):
            ix=slice(g*n,(g+1)*n);s=sum(xs[ix]);cap=int(M*X)
            if s>cap:xs[ix]=[v*cap//s for v in xs[ix]]
        den=X*D**d
        mn=[sum(xs[g*n+i]*int(a)**j for i,a in enumerate(qs) if xs[g*n+i])*D**(d-j) for g in range(2) for j in range(d+1)]
        U=max(Q(0),Q(max(abs(int(v)*den-sum(int(a)*m for a,m in zip(row,mn)))-int(err)*den for row,v,err in zip(ai,yi,bi)),S*den))
        w=np.rint((res.ineqlin.marginals[:r]-res.ineqlin.marginals[r:2*r])*X).astype(np.int64);wd=max(X,sum(abs(int(v)) for v in w));cd=S*wd
        coeff=[Q(sum(int(v)*int(a) for v,a in zip(w,ai[:,j]) if v),cd) for j in range(c)]
        supp=Q(0);add=[];splits=0
        for g in range(2):
            p=coeff[g*(d+1):(g+1)*(d+1)];ub,sp=bernstein_max(p,tol/40/M);splits+=sp;supp+=M*max(Q(0),ub)
            pp=np.array(list(map(float,p)));roots=np.polynomial.polynomial.polyroots(np.arange(1,len(pp))*pp[1:]) if len(pp)>1 else []
            cand=[.05,1.]+[float(z.real) for z in roots if abs(z.imag)<1e-7 and .05<z.real<1]
            z=max(cand,key=lambda q:np.polynomial.polynomial.polyval(q,pp));add.append(int(round(z*D)))
        L=max(Q(0),Q(sum(int(v)*int(a)-abs(int(v))*int(err) for v,a,err in zip(w,yi,bi)),cd)-supp)
        assert L<=U,(float(L),float(U));verify_time+=perf_counter()-t
        if L>bestL:bestL=L;dual={'w':w.tolist(),'denominator':wd}
        if bestU is None or U<bestU:bestU=U;atoms=[[(int(qs[i]),xs[g*n+i]) for i in range(n) if xs[g*n+i]] for g in range(2)]
        history.append({'points':n,'lower':float(bestL),'upper':float(bestU),'splits':splits})
        if bestU-bestL<=Q(str(tol)):break
        nxt=sorted(set(qs+add))
        if nxt==qs:break
        qs=nxt
    return dict(lower=float(bestL),upper=float(bestU),gap=float(bestU-bestL),points=history[-1]['points'],iterations=len(history),seconds=perf_counter()-start,lp_seconds=lp_time,verify_seconds=verify_time,lower_exact=str(bestL),upper_exact=str(bestU),history=history,dual=dual,atoms=atoms)
