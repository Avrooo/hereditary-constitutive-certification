import sys,json,time
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
P=Path(__file__).resolve().parent
sys.path[:0]=[str(P/'cm04_5'),str(P/'cm04_3')]
from physical import f_bounds,g_bounds,support,evalp
from production import upper,S
X=10**12

def frontier(A,y,W,epsilon,initial,maxiter=8):
 t=time.perf_counter();W=list(map(lambda v:F(str(v)),W));e=F(str(epsilon));G=len(W);R,C=A.shape;T=C//G
 ai=np.rint(A*S).astype(np.int64);yi=np.rint(y*S).astype(np.int64);a=ai/S;b=yi/S
 da=dy=F(1,10**10);assert np.max(abs(A-a))<float(da) and np.max(abs(y-b))<float(dy);delta=da*T*sum(W)
 qs=[sorted(set([F(i,32) for i in range(1,33)]+[F(1,1000),F(1,100),F(1,20)]+[F(q) for q,v in block])) for block in initial]
 L=F(0);U=None;witness=dual=None;hist=[]
 for it in range(maxiter):
  B=np.hstack([a[:,j*T:(j+1)*T]@(np.array(list(map(float,q)))[None,:]**np.arange(T)[:,None]) for j,q in enumerate(qs)])
  N=B.shape[1];M=np.zeros((G,N+1));j0=0
  for j,q in enumerate(qs):
   M[j,j0:j0+len(q)]=[float(f_bounds(x)[1]) for x in q];M[j,-1]=-float(W[j]);j0+=len(q)
  target=float(e-min(e/100,F(1,10**7)))
  res=linprog(np.r_[np.zeros(N),1],A_ub=np.vstack([np.c_[B,np.zeros(R)],np.c_[-B,np.zeros(R)],M]),b_ub=np.r_[b+target,-b+target,np.zeros(G)],bounds=(0,None),method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
  if not res.success:break
  ats=[];j0=0
  for q in qs:
   vs=[F(max(0,int(round(z*X))),X) for z in res.x[j0:j0+len(q)]];j0+=len(q);ats.append([(x,v) for x,v in zip(q,vs) if v])
  mass=[sum(v*f_bounds(x)[1] for x,v in z) for z in ats];alpha=max(m/w for m,w in zip(mass,W));mom=[sum((v*q**k for q,v in z),F(0)) for z in ats for k in range(T)]
  ur,_=upper(ai,yi,mom);ur+=dy+delta*alpha
  if ur<=e and (U is None or alpha<U):U=alpha;witness=dict(atoms=[[(str(q),str(v)) for q,v in z] for z in ats],residual_upper=str(ur),alpha_upper=str(alpha))
  # Negate LP marginals for upper residual inequality Bm<=y+eps.
  wf=res.ineqlin.marginals[:R]-res.ineqlin.marginals[R:2*R];norm=np.sum(abs(wf))
  if norm==0:break
  wi=np.rint(wf/norm*X).astype(np.int64);nz=np.flatnonzero(wi);den=sum(abs(int(wi[i])) for i in nz);assert den
  p=[F(sum(int(wi[i])*int(ai[i,k]) for i in nz),S*den) for k in range(C)];wy=F(sum(int(wi[i])*int(yi[i]) for i in nz),S*den)
  if wy<0:p=[-x for x in p];wy=-wy;wi=-wi
  sup=F(0);cand=[];defects=[]
  for j,q in enumerate(qs):
   pj=p[j*T:(j+1)*T];ub,lb,arg,_=support(pj,F(1,10**9),q,F(0));sup+=W[j]*ub;cand.append(arg);grid=max([F(0)]+[min(evalp(pj,x)*v for v in g_bounds(x)) for x in q]);defects.append(W[j]*(ub-grid))
  lower=max(F(0),(wy-e-dy)/(sup+delta))
  if lower>L:L=lower;dual=dict(indices=nz.tolist(),weights=[int(wi[i]) for i in nz],denominator=den,support_upper=str(sup),alpha_lower=str(L))
  assert U is None or L<=U
  hist.append(dict(iteration=it+1,lower=float(L),upper=None if U is None else float(U),rates=sum(map(len,qs))))
  if U is not None and U-L<=F(2,1000):break
  j=max(range(G),key=defects.__getitem__);q=cand[j]
  if q==0 or q in qs[j]:break
  qs[j]=sorted(qs[j]+[q])
 return dict(status='certified_gap' if U is not None and U-L<=F(2,1000) else 'valid_bounds_not_target',lower=float(L),upper=None if U is None else float(U),gap=None if U is None else float(U-L),iterations=len(hist),seconds=time.perf_counter()-t,history=hist,witness=witness,dual=dual,epsilon=epsilon,rows=R,reference_caps=list(map(float,W)))
if __name__=='__main__':
 out=[]
 for d in json.loads((P/'cm04_5/continuum_all_rates.json').read_text()):
  if d['kind']!='compatible':continue
  name=d['name'].removesuffix('_true_cap');z=np.load(P/'cm04_2/data'/f'{name}.npz')
  for eps in [1e-5,1e-3]:
   r=frontier(z['A'],z['y'],d['caps'],eps,d['atoms']);r['name']=name;out.append(r);print(name,eps,r['status'],r['lower'],r['upper'],r['seconds'],flush=True);(P/'v3_frontier.json').write_text(json.dumps(out,indent=2))
