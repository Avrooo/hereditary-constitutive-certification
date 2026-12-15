import numpy as np
from scipy.optimize import linprog
from fractions import Fraction as F
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cm03'))
from adaptive import bernstein_max
S=10**10; Q=10**8; X=10**11

def upper(ai,yi,m):
 # Safe vectorized integer residual plus exact moment-rounding allowance.
 z=max(1,max(abs(v) for v in m)); ar=int(np.max(np.abs(ai).sum(axis=1))); yr=int(np.max(abs(yi)))
 scale=min(10**12,max(1,int(F(2**61,1)/(max(1,ar)*(z+1)+yr))))
 mi=np.array([round(v*scale) for v in m],dtype=np.int64)
 err=max(abs(v-F(int(a),scale)) for v,a in zip(m,mi))
 if ar*max(abs(int(i)) for i in mi)+yr*scale>=2**62:
  raw=np.asarray([abs(int(v)*scale-sum(int(a)*int(b) for a,b in zip(r,mi))) for r,v in zip(ai,yi)],dtype=object)
 else:raw=np.abs(yi*scale-ai@mi)
 ub=F(int(max(raw)),S*scale)+F(ar,S)*err
 return ub,np.asarray(raw,dtype=float)/(S*scale)

def solve(A,y,M=(5,5),tol=1e-7,mode='joint',maxiter=60,grid=129,eps=None):
 start=time.perf_counter();ai=np.rint(np.asarray(A)*S).astype(np.int64);yi=np.rint(np.asarray(y)*S).astype(np.int64);A=ai/S;y=yi/S;M=list(map(int,M));g=len(M);r,c=A.shape;d=c//g-1; assert c==g*(d+1)
 ns=grid if mode=='grid' else 9; qs=[sorted(set(np.rint(np.linspace(Q//20,Q,ns)).astype(int).tolist())) for _ in M]
 ix=np.arange(r) if mode!='joint' else np.sort(np.argsort(np.linalg.norm(A,axis=1)+abs(y))[-min(12,r):]); hist=[];bestL=F(0);bestU=None;lp_s=0;check_s=0;bestdual=None;bestat=None
 for it in range(maxiter):
  t=time.perf_counter(); B=np.hstack([A[ix,j*(d+1):(j+1)*(d+1)]@((np.array(q)/Q)[None,:]**np.arange(d+1)[:,None]) for j,q in enumerate(qs)]);n=B.shape[1];h=len(ix);mass=np.zeros((g,n+1));j0=0
  for j,q in enumerate(qs):mass[j,j0:j0+len(q)]=1;j0+=len(q)
  C=np.vstack([np.column_stack([B,-np.ones(h)]),np.column_stack([-B,-np.ones(h)]),mass]);res=linprog(np.r_[np.zeros(n),1],A_ub=C,b_ub=np.r_[y[ix],-y[ix],M],bounds=(0,None),method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9});lp_s+=time.perf_counter()-t
  if not res.success:raise RuntimeError(res.message)
  t=time.perf_counter();at=[];j0=0
  for j,q in enumerate(qs):
   v=[max(0,int(np.floor(z*X))) for z in res.x[j0:j0+len(q)]];j0+=len(q);s=sum(v)
   if s>M[j]*X:v=[z*M[j]*X//s for z in v]
   at.append([(a,b) for a,b in zip(q,v) if b])
  m=[sum((F(w,X)*F(q,Q)**j for q,w in a),F(0)) for a in at for j in range(d+1)];u,err=upper(ai,yi,m);us,_=upper(ai[ix],yi[ix],m)
  w=np.rint((res.ineqlin.marginals[:h]-res.ineqlin.marginals[h:2*h])*X).astype(np.int64);den=max(X,sum(abs(int(v)) for v in w));cd=S*den
  coeff=[F(sum(int(a)*int(b) for a,b in zip(w,ai[ix,j]) if a),cd) for j in range(c)]; wy=F(sum(int(a)*int(b) for a,b in zip(w,yi[ix])),cd)
  supp=F(0);gridsupp=F(0);adds=[];defects=[]
  for j,q in enumerate(qs):
   p=coeff[j*(d+1):(j+1)*(d+1)];ub,_=bernstein_max(p,tol/(100*max(1,sum(M))))
   def val(x):
    v=F(0);t=F(x,Q)
    for z in p[::-1]:v=v*t+z
    return v
   fp=np.array(list(map(float,p))); roots=np.polynomial.polynomial.polyroots(np.arange(1,len(fp))*fp[1:]) if d else []
   cand=[Q//20,Q]+[int(round(z.real*Q)) for z in roots if abs(z.imag)<1e-7 and .05<z.real<1];adds.append(max(cand,key=val))
   vg=max([F(0)]+[val(x) for x in q]);su=max(F(0),ub);supp+=M[j]*su;gridsupp+=M[j]*vg;defects.append(M[j]*(su-vg))
  l=max(F(0),wy-supp);lg=wy-gridsupp;assert l<=u
  if l>bestL:bestL=l;bestdual={'indices':ix.tolist(),'w':w.tolist(),'denominator':den}
  if bestU is None or u<bestU:bestU=u;bestat=at
  row=max(F(0),u-us);spectral=supp-gridsupp;restricted=max(F(0),us-lg);assert u-l<=row+spectral+restricted
  check_s+=time.perf_counter()-t;hist.append({'rows':len(ix),'columns':sum(map(len,qs)),'L':float(bestL),'U':float(bestU),'row_defect':float(row),'spectral_defect':float(spectral),'restricted_gap':float(restricted)})
  if bestU-bestL<=F(str(tol)) or (eps is not None and (bestL>F(str(eps)) or bestU<=F(str(eps)))):break
  if mode=='grid':break
  old=(len(ix),tuple(map(len,qs)))
  if mode=='joint' and row>F(str(tol))/4:
   unseen=np.setdiff1d(np.arange(r),ix);new=unseen[np.argsort(err[unseen])[-min(8,len(unseen)):]] if len(unseen) else [];ix=np.union1d(ix,new).astype(int)
  for j in range(g):
   if defects[j]>F(str(tol))/(4*g):
    if adds[j] not in qs[j]:qs[j]=sorted(qs[j]+[adds[j]])
    else:
     k=max(range(len(qs[j])-1),key=lambda k:qs[j][k+1]-qs[j][k]);a,b=qs[j][k:k+2];mid=(a+b)//2
     if a<mid<b:qs[j]=sorted(qs[j]+[mid])
  if old==(len(ix),tuple(map(len,qs))):break
 return {'lower':float(bestL),'upper':float(bestU),'gap':float(bestU-bestL),'lower_exact':str(bestL),'upper_exact':str(bestU),'iterations':len(hist),'rows':hist[-1]['rows'],'columns':hist[-1]['columns'],'seconds':time.perf_counter()-start,'lp_seconds':lp_s,'verify_seconds':check_s,'history':hist,'atoms':bestat,'dual':bestdual,'resolved_gap':bestU-bestL<=F(str(tol))}
