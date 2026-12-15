import numpy as np
from scipy.optimize import linprog
from fractions import Fraction as F
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cm03'))
from adaptive import bernstein_max
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"cm04_2"))
from safeguard import localub,val as rational_val
S=10**10; Q=10**8; X=10**11

def upper(ai,yi,m):
 # Radix-split integer dot products: exact residual of rounded moments at 10^-12 resolution.
 # Only the final worst residual uses arbitrary precision. Fall back to Python integers if bounds fail.
 c=ai.shape[1]; ma=max(abs(int(ai.min())),abs(int(ai.max()))); yr=max(abs(int(yi.min())),abs(int(yi.max())))
 ar=int(np.max(np.abs(ai).sum(axis=1))) if ma*c<2**62 else max(sum(abs(int(v)) for v in row) for row in ai)
 base=10**6;scale=base**2;mi=[round(v*scale) for v in m];err=max(abs(v-F(a,scale)) for v,a in zip(m,mi));high=[v//base for v in mi];low=[v%base for v in mi]
 if max(map(abs,high))*ar+yr*base+ar+2<2**60 and ar*base<2**60:
  h=yi*base-ai@np.array(high,dtype=np.int64);l=-ai@np.array(low,dtype=np.int64);h=h+l//base;l=l%base
  neg=h<0;h=np.where(neg,-h-(l!=0),h);l=np.where(neg,(-l)%base,l);mh=int(max(h));ml=int(max(l[h==mh]));maxnum=mh*base+ml;res=h.astype(float)/(S*base)+l.astype(float)/(S*scale)
 else:
  raw=[abs(int(v)*scale-sum(int(a)*b for a,b in zip(row,mi))) for row,v in zip(ai,yi)];maxnum=max(raw);res=np.asarray(raw,dtype=float)/(S*scale)
 ub=F(maxnum,S*scale)+F(ar,S)*err
 return ub,res

def solve(A,y,M=(5,5),tol=1e-7,mode='joint',maxiter=60,grid=129,eps=None,root_acceleration=True,precision=11):
 X=10**precision; ft=1e-9 if precision<=11 else 1e-10
 assert max(np.max(abs(A)),np.max(abs(y)))<=1000
 start=time.perf_counter();ai=np.rint(np.asarray(A)*S).astype(np.int64);yi=np.rint(np.asarray(y)*S).astype(np.int64);A=ai/S;y=yi/S;M=list(map(int,M));g=len(M);r,c=A.shape;d=c//g-1; assert c==g*(d+1)
 ns=grid if mode=='grid' else 9; qs=[sorted(set(np.rint(np.linspace(Q//20,Q,ns)).astype(int).tolist())) for _ in M]
 ix=np.arange(r) if mode!='joint' else np.sort(np.argsort(np.linalg.norm(A,axis=1)+abs(y))[-min(12,r):]); hist=[];bestL=F(0);bestU=None;lp_s=0;check_s=0;bestdual=None;bestat=None;status="iteration_limit";fallbacks=0
 assert max(np.max(abs(A)),np.max(abs(y)))<=1000
 rounding=(F(1,2*S)+F(1,10**12))*(1+sum(M)*(d+1))
 for it in range(maxiter):
  t=time.perf_counter(); B=np.hstack([A[ix,j*(d+1):(j+1)*(d+1)]@((np.array(q)/Q)[None,:]**np.arange(d+1)[:,None]) for j,q in enumerate(qs)]);n=B.shape[1];h=len(ix);mass=np.zeros((g,n+1));j0=0
  for j,q in enumerate(qs):mass[j,j0:j0+len(q)]=1;j0+=len(q)
  C=np.vstack([np.column_stack([B,-np.ones(h)]),np.column_stack([-B,-np.ones(h)]),mass]);res=linprog(np.r_[np.zeros(n),1],A_ub=C,b_ub=np.r_[y[ix],-y[ix],M],bounds=(0,None),method='highs',options={'primal_feasibility_tolerance':ft,'dual_feasibility_tolerance':ft});lp_s+=time.perf_counter()-t
  if not res.success:
   status="master_failure"
   if bestU is None:bestU=F(max(abs(int(v)) for v in yi),S);hist.append({"rows":len(ix),"columns":sum(map(len,qs)),"action":"zero_witness"})
   break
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
  check_s+=time.perf_counter()-t;hist.append({'rows':len(ix),'columns':sum(map(len,qs)),'L':float(bestL),'U':float(bestU),'row_defect':float(row),'spectral_defect':float(spectral),'restricted_gap':float(restricted),'action':''})
  if bestU-bestL<=F(str(tol)):status='certified';break
  if eps is not None and (bestL-rounding>F(str(eps)) or bestU+rounding<=F(str(eps))):status='decision';break
  if mode=='grid':status='grid_gap';break
  if restricted>F(str(tol))/3:status='unresolved_master';break
  old=(len(ix),tuple(map(len,qs)))
  if mode=='joint' and row>F(str(tol))/3:
   unseen=np.setdiff1d(np.arange(r),ix);new=unseen[np.argsort(err[unseen])[-min(8,len(unseen)):]] if len(unseen) else []
   if len(new):
    ex=max(abs(F(int(yi[i]),S)-sum(F(int(a),S)*v for a,v in zip(ai[i],m))) for i in new)
    if ex>us:ix=np.union1d(ix,new).astype(int);hist[-1]['action']='row'
    else:ix=np.arange(r);fallbacks+=1;hist[-1]['action']='all_rows_fallback'
    continue
  j=max(range(g),key=defects.__getitem__);q=qs[j];p=coeff[j*(d+1):(j+1)*(d+1)]
  vv=[rational_val(p,F(x,Q)) for x in q];vg=max([F(0)]+vv);k=adds[j]
  if root_acceleration and k not in q and M[j]*(rational_val(p,F(k,Q))-vg)>F(str(tol))/(12*g):
   qs[j]=sorted(q+[k]);hist[-1]['action']='root';continue
  ubs=[localub(p,F(a,Q),F(b,Q),pa,pb) for a,b,pa,pb in zip(q[:-1],q[1:],vv[:-1],vv[1:])]
  k=max(range(len(ubs)),key=ubs.__getitem__);a,b=q[k:k+2];mid=(a+b)//2
  if a<mid<b and M[j]*(max(F(0),ubs[k])-vg)>F(str(tol))/(4*g):
   qs[j]=sorted(q+[mid]);fallbacks+=1;hist[-1]['action']='verified_bisection'
  else:status='unresolved_spectral_precision';break
 return {'status':status,'fallbacks':fallbacks,'raw_lower':float(max(0,bestL-rounding)),'raw_upper':float(bestU+rounding),'rounding_bound':float(rounding),'lower':float(bestL),'upper':float(bestU),'gap':float(bestU-bestL),'lower_exact':str(bestL),'upper_exact':str(bestU),'iterations':len(hist),'rows':hist[-1]['rows'],'columns':hist[-1]['columns'],'seconds':time.perf_counter()-start,'lp_seconds':lp_s,'verify_seconds':check_s,'history':hist,'weight_denominator':X,'spectral_denominator':Q,'atoms':bestat,'dual':bestdual,'resolved_gap':bestU-bestL<=F(str(tol))}
