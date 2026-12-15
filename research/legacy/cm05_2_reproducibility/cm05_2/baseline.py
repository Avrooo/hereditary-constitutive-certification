"""Objective-aligned finite-rate minimax and illustrative constrained identification baselines.
Not a reproduction of EUCLID or modified CRE. All fit the same mechanical arrays and physical caps.
"""
import os,sys,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'cm04_5'));from physical import solve,F
rng=np.random.default_rng(5700)
ref=json.load(open(P.parent/'cm04_5'/'continuum_all_rates.json'))
def proj(v,W,n):
 x=v.copy()
 for j,w in enumerate(W):
  a=x[j*n:(j+1)*n];b=np.maximum(a,0)
  if b.sum()>w:
   s=np.sort(a)[::-1];cs=np.cumsum(s)-w;rho=np.nonzero(s>cs/np.arange(1,n+1))[0][-1];b=np.maximum(a-cs[rho]/(rho+1),0)
  x[j*n:(j+1)*n]=b
 return x
def fit_ls(B,y,W,n,reg=0.,kind='l1'):
 t=time.perf_counter();scale=max(np.linalg.norm(y),1e-15);Bs=B/scale;ys=y/scale;G=Bs.T@Bs;c=-(Bs.T@ys);const=.5*ys@ys
 if kind=='l1':c+=reg
 if kind=='smooth':
  D=np.diff(np.eye(n),axis=0);G+=reg*np.kron(np.eye(len(W)),D.T@D)
 Lip=np.linalg.eigvalsh(G)[-1];x=np.zeros(G.shape[0]);z=x.copy();t0=1.;gap=np.inf
 for it in range(1,5001):
  xn=proj(z-(G@z+c)/Lip,W,n);tn=(1+np.sqrt(1+4*t0*t0))/2;z=xn+(t0-1)/tn*(xn-x);x=xn;t0=tn
  if it%100==0:
   grad=G@x+c;lin=sum(w*min(0,grad[j*n:(j+1)*n].min()) for j,w in enumerate(W));gap=max(0,float(grad@x-lin))
   if gap<1e-10:break
 return dict(residual=float(np.max(abs(B@x-y))),rms=float(np.sqrt(np.mean((B@x-y)**2))),seconds=time.perf_counter()-t,iterations=it,objective_gap=gap,active=int(sum(x>1e-7)),mass=[float(v) for v in x.reshape(-1,n).sum(axis=1)])
def grid(A,y,W,n):
 t=time.perf_counter();q=np.unique(np.r_[np.geomspace(1e-8,.03,8),np.linspace(.04,1,n)]);n=len(q);g=np.divide(1-q,-np.log(q),out=np.ones_like(q),where=q!=1);T=A.shape[1]//len(W);K=g[None,:]*q[None,:]**np.arange(T)[:,None];B=np.hstack([A[:,j*T:(j+1)*T]@K for j in range(len(W))]);M=B.shape[1];N=len(y);S=np.kron(np.eye(len(W)),np.ones((1,n)));r=linprog(np.r_[np.zeros(M),1.],A_ub=np.r_[np.c_[B,-np.ones(N)],np.c_[-B,-np.ones(N)],np.c_[S,np.zeros(len(W))]],b_ub=np.r_[y,-y,W],bounds=(0,None),method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9});assert r.success
 return B,n,dict(residual=float(np.max(abs(B@r.x[:-1]-y))),seconds=time.perf_counter()-t,atoms=int(sum(r.x[:-1]>1e-7)))
out=[]
for x in ref:
 name=x['name'].removesuffix('_true_cap');z=np.load(P.parent/'cm04_2'/'data'/f'{name}.npz');A,y=z['A'],z['y'];W=np.array(x['caps']);B,n,coarse=grid(A,y,W,33);B2,n2,fine=grid(A,y,W,129)
 methods={'grid_minimax_41':coarse,'grid_minimax_137':fine,'nonnegative_LS':fit_ls(B,y,W,n),'sparse_L1':fit_ls(B,y,W,n,1e-5),'smooth_L2':fit_ls(B,y,W,n,1e-5,'smooth')}
 row=dict(name=name,kind=x['kind'],rows=len(y),ref_lower=x['lower'],ref_upper=x['upper'],methods=methods);out.append(row);print(name,x['lower'],x['upper'],{k:round(v['residual'],9) for k,v in methods.items()},flush=True);(P/'baseline.json').write_text(json.dumps(out,indent=2))
