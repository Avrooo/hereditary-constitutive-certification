"""Independent moment-cone outer approximation in Chebyshev basis; no spectral grid.
LP cuts from PSD moment matrices, exact rational dual lower and feasible-moment upper bounds.
"""
import sys,json,time,numpy as np
from pathlib import Path
from fractions import Fraction as F
from scipy.optimize import linprog
P=Path(__file__).parent;sys.path.insert(0,str(P.parent/'cm04_3'));from production import upper,solve
S=10**10;D=10**10

def mul(a,b):
 c=[F(0)]*(len(a)+len(b)-1)
 for i,x in enumerate(a):
  for j,y in enumerate(b):
   if x and y:c[i+j]+=x*y/2;c[abs(i-j)]+=x*y/2
 return c

def setup(T):
 d=T-1;z=[F(1)];Q=[]
 for k in range(T):Q.append(z+[F(0)]*(T-len(z)));z=mul(z,[F(21,40),F(19,40)])
 if d%2:r=d//2;spec=[(r+1,[F(1),F(1)]),(r+1,[F(1),F(-1)])]
 else:r=d//2;spec=[(r+1,[F(1)]),(r,[F(1,2),F(0),F(-1,2)])]
 H=[]
 for n,w in spec:
  if not n:continue
  C=np.zeros((n,n,T))
  for i in range(n):
   for j in range(n):
    v=mul(mul([F(0)]*i+[F(1)],[F(0)]*j+[F(1)]),w);C[i,j,:len(v)]=list(map(float,v))
  H.append((C,w))
 return Q,H

def pd_exact(H,v):
 # Exact LDL for positive definiteness; semidefinite boundary repaired via positive uniform mixture.
 for C,_ in H:
  n=len(C);A=[[sum(F(float(C[i,j,k]))*v[k] for k in range(len(v)) if C[i,j,k]) for j in range(n)] for i in range(n)]
  for k in range(n):
   if A[k][k]<=0:return False
   for i in range(k+1,n):
    for j in range(k+1,n):A[i][j]-=A[i][k]*A[k][j]/A[k][k]
 return True

def opt(A,y,M,tol=1e-7,limit=100):
 t0=time.perf_counter();g=len(M);T=A.shape[1]//g;Q,H=setup(T);Qf=np.array(Q,dtype=float);ai=np.rint(A*S).astype('int64');yi=np.rint(y*S).astype('int64');B=np.hstack([ai[:,j*T:(j+1)*T]/S@Qf for j in range(g)]);Y=yi/S;R=len(y);cuts=[];ix=np.arange(R) if R<200 else np.argsort(np.linalg.norm(B,axis=1)+abs(Y))[-min(24,R):];bounds=[(0 if k==0 else -M[j],M[j]) for j in range(g) for k in range(T)]+[(0,None)];hist=[];lo=F(0);up=F(max(abs(int(z)) for z in yi),S);best=None
 for it in range(limit):
  n=len(ix);C=np.vstack([np.c_[B[ix],-np.ones(n)],np.c_[-B[ix],-np.ones(n)]]+[np.r_[-np.array(p,dtype=float),0][None,:] for p in cuts]);b=np.r_[Y[ix],-Y[ix],np.zeros(len(cuts))];res=linprog(np.r_[np.zeros(g*T),1],A_ub=C,b_ub=b,bounds=bounds,method='highs',options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9});
  if not res.success:break
  c=res.x[:-1];err=np.abs(B@c-Y);maxres=max(err);new=[];mineig=0
  for j in range(g):
   for H0,w0 in H:
    mat=H0@c[j*T:(j+1)*T];ev,V=np.linalg.eigh(mat);mineig=min(mineig,ev[0]);
    for z in np.where(ev< -1e-9)[0]:
     v=[F(int(round(x*10**6)),10**6) for x in V[:,z]];p=mul(mul(v,v),w0);p=p+[F(0)]*(T-len(p));new.append([F(0)]*(j*T)+p+[F(0)]*((g-j-1)*T))
  # rigorous lower using cut multipliers and exact box support
  dual=res.ineqlin.marginals;ww=np.rint((dual[:n]-dual[n:2*n])*D).astype('int64');den=max(D,sum(abs(int(x)) for x in ww));w=[F(int(x),den) for x in ww];alpha=[F(max(0,int(round(-x*D))),den) for x in dual[2*n:]];coef=[]
  for j in range(g):
   p=[sum(w[i]*int(ai[k,j*T+l]) for i,k in enumerate(ix) if w[i])/S for l in range(T)];coef.extend([sum(p[k]*Q[k][l] for k in range(T)) for l in range(T)])
  for a,p in zip(alpha,cuts):
   if a:coef=[x+a*z for x,z in zip(coef,p)]
  L=sum(w[i]*int(yi[k]) for i,k in enumerate(ix))/S-sum(M[j]*(max(F(0),coef[j*T])+sum(abs(x) for x in coef[j*T+1:(j+1)*T])) for j in range(g));lo=max(lo,L)
  # Independently construct a feasible moment vector, using exact PSD verification and uniform measure repair.
  # Only attempt when reasonably close to moment feasibility.
  if mineig>-1e-4:
   cc=[]
   for j in range(g):
    v=[F(int(round(x*D)),D) for x in c[j*T:(j+1)*T]];v[0]=min(F(M[j]),max(F(0),v[0]));uniform=[F(M[j],2)* (F(0) if k%2 else F(1,1-k*k)) for k in range(T)];
    for e in [F(0)]+[F(10)**(-k) for k in reversed(range(0,11))]:
     m=[(1-e)*x+e*z for x,z in zip(v,uniform)]
     if pd_exact(H,m):cc.extend(m);break
   if len(cc)==g*T:
    mm=[sum(Q[k][l]*cc[j*T+l] for l in range(T)) for j in range(g) for k in range(T)];u,_=upper(ai,yi,mm)
    if u<up:up=u;best=list(map(str,cc))
  assert lo<=up,(float(lo),float(up));hist.append(dict(iteration=it,rows=len(ix),cuts=len(cuts),LP=float(res.fun),lower=float(lo),upper=float(up),mineig=float(mineig)))
  if up-lo<=F(str(tol)):break
  if maxres-res.fun>tol/10:
   ix=np.union1d(ix,np.argsort(err)[-min(12,R):]);
  cuts.extend(new)
  if not new and maxres-res.fun<=tol/10:break
 return dict(seconds=time.perf_counter()-t0,lower=float(lo),upper=float(up),gap=float(up-lo),certified=up-lo<=F(str(tol)),rows=len(ix),cuts=len(cuts),iterations=len(hist),history=hist,feasible_moments=best,lower_exact=str(lo),upper_exact=str(up))
if __name__=='__main__':
 rng=np.random.default_rng(93);out=[];cases=[]
 for T in [3,5,8]:
  for kind in ['linear','nonlinear']:
   q=np.array([.21,.78]);m=np.array([sum(np.array([.8,.5])*q**k) for k in range(T)]);A=rng.normal(size=(4*T,T));y=A@m+(0 if kind=='linear' else rng.normal(size=len(A))*.07);cases.append((f'synthetic_{T}_{kind}',A,y,(5,)))
 for name in ['fixed_hole_0','fixed_hole_300','fixed_notch_300','field_hole_nonlinear']:
  z=np.load(P.parent/'cm04_2'/'data'/f'{name}.npz');cases.append((name,z['A'],z['y'],(5,5)))
 for name,A,y,M in cases:
  a=opt(A,y,M,tol=7e-8,limit=100);r=solve(A,y,M=M,tol=7e-8);row=dict(name=name,moment=a,spectral={k:r[k] for k in ['seconds','lower','upper','gap','status']});out.append(row);print(name,{k:a[k] for k in ['seconds','lower','upper','gap','certified','iterations','cuts']},row['spectral'],flush=True);(P/'moment.json').write_text(json.dumps(out,indent=2))
