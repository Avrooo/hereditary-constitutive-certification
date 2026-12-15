import numpy as np, json, time, math
from pathlib import Path
from fractions import Fraction as F
from scipy.optimize import linprog
from math import comb,lcm
P=Path(__file__).parent; S=10**10; X=10**12

def val(p,q):
    v=F(0)
    for z in p[::-1]:v=v*q+z
    return v

def localub(p,a,b,pa,pb):
    d=len(p)-1; h=b-a
    C=sum(k*(k-1)*abs(p[k])*max(abs(a),abs(b))**(k-2) for k in range(2,d+1))
    ub=max(pa,pb)+C*h*h/8
    power=[sum(p[j]*comb(j,k)*a**(j-k)*h**k for j in range(k,d+1)) for k in range(d+1)]
    bern=max(sum(power[k]*F(comb(i,k),comb(d,k)) for k in range(i+1)) for i in range(d+1))
    return min(ub,bern)

def supports(p,grid):
    v=[val(p,q) for q in grid]; s=max([F(0)]+v)
    b=[localub(p,a,z,pa,pz) for a,z,pa,pz in zip(grid[:-1],grid[1:],v[:-1],v[1:])]
    k=max(range(len(b)),key=b.__getitem__)
    return s,max(s,b[k]),k

def residuals(ai,yi,m):
    D=lcm(*(v.denominator for v in m)); z=[v.numerator*(D//v.denominator) for v in m]
    return [abs(int(b)*D-sum(int(a)*c for a,c in zip(row,z) if c)) for row,b in zip(ai,yi)],S*D

def safe(A,y,g,tol=1e-7,maxiter=100,perturb=True):
    start=time.perf_counter(); tau=F(str(tol)); ai=np.rint(A*S).astype('int64');yi=np.rint(y*S).astype('int64');A=ai/S;y=yi/S
    r,c=A.shape;d=c//g-1;M=[5]*g; assert c==g*(d+1)
    grids=[[F(1,20)+F(19,20)*F(i,8) for i in range(9)] for _ in M]
    ix=np.sort(np.argsort(np.linalg.norm(A,axis=1)+abs(y))[-min(12,r):]); bestL=F(0);bestU=None;hist=[];reason='iteration_limit'
    for it in range(maxiter):
        B=np.hstack([A[ix,j*(d+1):(j+1)*(d+1)]@np.array([[float(q**k) for q in Q] for k in range(d+1)]) for j,Q in enumerate(grids)])
        h,n=B.shape; mass=np.zeros((g,n+1));off=0
        for j,Q in enumerate(grids):mass[j,off:off+len(Q)]=1;off+=len(Q)
        sol=linprog(np.r_[np.zeros(n),1],A_ub=np.vstack([np.c_[B,-np.ones(h)],np.c_[-B,-np.ones(h)],mass]),b_ub=np.r_[y[ix],-y[ix],M],bounds=(0,None),method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        if not sol.success:reason='master_failure';break
        alpha=float(tau)/(100*(1+np.max(abs(y))+sum(M)*np.max(np.sum(abs(A),axis=1)))) if perturb else 0
        off=0;m=[]
        for j,Q in enumerate(grids):
            z=[max(0,math.floor(float(v)*(1-alpha)*X)) for v in sol.x[off:off+len(Q)]];off+=len(Q)
            if sum(z)>M[j]*X:z=[v*M[j]*X//sum(z) for v in z]
            m.extend(sum((F(v,X)*q**k for v,q in zip(z,Q) if v),F(0)) for k in range(d+1))
        rr,den=residuals(ai,yi,m); im=max(range(r),key=rr.__getitem__);u=F(rr[im],den);us=F(max(rr[i] for i in ix),den)
        wi=[round(float(v)*(1-alpha)*X) for v in sol.ineqlin.marginals[:h]-sol.ineqlin.marginals[h:2*h]];wd=max(X,sum(map(abs,wi)))
        p=[F(sum(v*int(ai[i,k]) for v,i in zip(wi,ix) if v),S*wd) for k in range(c)];wy=F(sum(v*int(yi[i]) for v,i in zip(wi,ix)),S*wd)
        ss=[];bb=[];kk=[]
        for j,Q in enumerate(grids):
            s,b,k=supports(p[j*(d+1):(j+1)*(d+1)],Q);ss.append(s);bb.append(b);kk.append(k)
        ell=wy-sum(M[j]*ss[j] for j in range(g));L=wy-sum(M[j]*bb[j] for j in range(g));rm=u-us;mg=us-ell;sd=[M[j]*(bb[j]-ss[j]) for j in range(g)]
        assert min(rm,mg,*sd)>=0 and u-L==rm+mg+sum(sd)
        bestL=max(bestL,L);bestU=u if bestU is None else min(u,bestU);assert bestL<=bestU
        rec=dict(rows=len(ix),columns=sum(map(len,grids)),gap=float(bestU-bestL),master=float(mg),row=float(rm),spec=float(sum(sd)),action='');hist.append(rec)
        if bestU-bestL<=tau:rec['action']='certified';reason='certified';break
        if mg>tau/3:rec['action']='unresolved_master';reason='master_gap';break
        if rm>tau/3:
            assert im not in ix
            unseen=sorted(set(range(r))-set(ix),key=rr.__getitem__,reverse=True)[:8];assert rr[unseen[0]]==rr[im]
            ix=np.union1d(ix,unseen).astype(int);rec['action']='row';continue
        j=max(range(g),key=sd.__getitem__);assert sd[j]>tau/(3*g)
        k=kk[j];Q=grids[j];a,b=Q[k:k+2]
        C=max(sum(k*(k-1)*abs(F(int(row[j*(d+1)+k]),S)) for k in range(2,d+1)) for row in ai)
        assert M[j]*C*(b-a)**2/8>tau/(3*g)
        Q.insert(k+1,(a+b)/2);rec['action']='spectral_bisection';rec['block']=j;rec['width']=float(b-a)
    return dict(reason=reason,lower=float(bestL),upper=float(bestU) if bestU is not None else None,gap=float(bestU-bestL) if bestU is not None else None,seconds=time.perf_counter()-start,iterations=len(hist),history=hist)

if __name__=='__main__':
    res=[]
    for name in ['fixed_hole_0','fixed_hole_300','fixed_notch_0','fixed_notch_300','field_hole_nonlinear','field_notch_nonlinear']:
        z=np.load(P/'data'/f'{name}.npz');a=safe(z['A'],z['y'],2,tol=1e-7);a['name']=name;res.append(a);print(name,a['reason'],a['gap'],a['seconds'],a['iterations'],flush=True);(P/'safe.json').write_text(json.dumps(res,indent=2))
    rng=np.random.default_rng(201)
    for i in range(12):
        A=rng.normal(size=(35,8));q=F(17+i,37);m=np.array([float(q**k) for k in range(8)]);y=A@m
        if i%3==1:y=A@(-m)
        if i%3==2:y=y+rng.normal(scale=.02,size=len(y))
        a=safe(A,y,1,tol=1e-7);a['name']=f'synthetic_{i:02}';res.append(a);print(a['name'],a['reason'],a['gap'],a['seconds'],a['iterations'],flush=True);(P/'safe.json').write_text(json.dumps(res,indent=2))
