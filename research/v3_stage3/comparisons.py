"""Time-domain finite-grid sparse regression/clustering and fixed-metric CRE-style comparator.
Not a reproduction of the frequency-domain EUCLID or full mCRE algorithms."""
import sys,json,time
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from scipy.sparse import coo_matrix,csc_matrix
from scipy.sparse.linalg import splu
from scipy.cluster.vq import kmeans2
from solver import f_bounds,g_bounds,upper,S
P=Path(__file__).parent;old=P.parent/'v3_stage2';sys.path.insert(0,str(old/'cm04_core'))
from q1 import setup
ref=json.loads((old/'cm04_5/continuum_all_rates.json').read_text())
def project(x,W,lens):
 out=[];k=0
 for w,n in zip(W,lens):
  v=x[k:k+n];k+=n;b=np.maximum(v,0)
  if b.sum()>w:
   s=np.sort(v)[::-1];cs=np.cumsum(s)-w;rho=np.flatnonzero(s>cs/np.arange(1,n+1))[-1];b=np.maximum(v-cs[rho]/(rho+1),0)
  out.extend(b)
 return np.array(out)
def fit(G,c,W,lens,reg=0,maxit=8000):
 # Certified not claimed: convex QP approximate solver, report FW gap.
 scale=max(np.linalg.norm(c,np.inf),1e-30);G=G/scale;c=c/scale-reg;L=max(np.linalg.eigvalsh(G)[-1],1e-30);x=np.zeros(len(c));z=x.copy();t=1.;gap=None
 for it in range(1,maxit+1):
  u=project(z-(G@z-c)/L,W,lens);tt=(1+np.sqrt(1+4*t*t))/2;z=u+(t-1)/tt*(u-x);x=u;t=tt
  if it%100==0:
   grad=G@x-c;k=0;v=0
   for w,n in zip(W,lens):v+=w*min(0,grad[k:k+n].min());k+=n
   gap=max(0,float((grad@x-v)*scale))
   if gap/scale<1e-9:break
 return x,it,gap

def design(A,qs):
 T=A.shape[1]//len(qs);Bs=[]
 for j,q in enumerate(qs):
  z=np.array(list(map(float,q)));g=np.array([float(g_bounds(v)[0]) for v in q]);Bs.append(A[:,j*T:(j+1)*T]@(g*z[None,:]**np.arange(T)[:,None]))
 return np.hstack(Bs)
def verify(A,y,W,qs,x):
 # Round physical masses downward and transform using a rational lower g.
 # This generates a feasible *transformed* witness with physical cap exactly checked.
 T=A.shape[1]//len(W);ai=np.rint(A*S).astype(np.int64);yi=np.rint(y*S).astype(np.int64);k=0;ats=[]
 for w,q in zip(W,qs):
  a=[F(max(0,int(v*10**12)),10**12) for v in x[k:k+len(q)]];k+=len(q);s=sum(a);cap=F(str(w));a=[v*min(F(1),cap/s) for v in a] if s else a
  block=[(z,v*g_bounds(z)[0]) for z,v in zip(q,a) if v];assert sum(v*f_bounds(z)[1] for z,v in block)<=cap;ats.append(block)
 m=[sum((v*z**l for z,v in block),F(0)) for block in ats for l in range(T)];U,_=upper(ai,yi,m);U+=F(1,S)*(1+T*sum(F(str(w)) for w in W));return float(U),[[(str(z),str(v)) for z,v in b] for b in ats]
def cluster(q,x,n=3):
 # Equilibrium separate; cluster active finite modes in log(rate) with mass-weighted Lloyd iteration.
 ii=[i for i in range(len(q)) if q[i]<1 and x[i]>1e-6];out=[F(1)]
 if ii:
  z=np.log(-np.log(np.array([float(q[i]) for i in ii])));w=x[ii];k=min(n,len(ii));c=np.quantile(z,(np.arange(k)+.5)/k)
  for _ in range(50):
   a=np.argmin(abs(z[:,None]-c[None,:]),axis=1);new=np.array([np.average(z[a==j],weights=w[a==j]) if np.any(a==j) else c[j] for j in range(k)])
   if np.max(abs(new-c))<1e-12:break
   c=new
  out.extend(F(str(float(np.clip(np.exp(-np.exp(v)),1e-12,1-1e-12)))) for v in c)
 return sorted(set(out))
def metric(kind,steps):
 p,e,ix,B,wt,bd,move,free=setup(12,kind);nd=2*len(p);c,s=np.cos(np.pi/6),np.sin(np.pi/6);a=np.array([c*c,s*s,c*s]);D=np.array([[4/3,-2/3,0],[-2/3,4/3,0],[0,0,1.]])+np.array([[1.,1,0],[1,1,0],[0,0,0]])+np.outer(a,a)
 K=coo_matrix((np.einsum('eg,egia,ij,egjb->eab',wt,B,D,B).ravel(),(np.broadcast_to(ix[:,:,None],(len(e),8,8)).ravel(),np.broadcast_to(ix[:,None,:],(len(e),8,8)).ravel())),shape=(nd,nd)).tocsc()
 Q=coo_matrix((np.ones(len(free)+len(move)),(np.r_[free,move],np.r_[np.arange(len(free)),np.repeat(len(free),len(move))])),shape=(nd,len(free)+1)).tocsc();fac=splu((Q.T@K@Q).tocsc());nr=len(free)+1
 def apply(v):return np.concatenate([fac.solve(v[i:i+nr]) for i in range(0,len(v),nr)],axis=0)
 return apply

def calc(A,y,W,qs,method,apply=lambda x:x):
 start=time.perf_counter();B=design(A,qs);G=B.T@apply(B);c=B.T@apply(y);lens=list(map(len,qs));reg=1e-6 if method=='sparse_cluster' else 0
 x,it,gap=fit(G,c,W,lens,reg);pre=int(sum(x>1e-6));initialgap=gap
 if method=='sparse_cluster':
  qn=[];k=0
  for q in qs:qn.append(cluster(q,x[k:k+len(q)]));k+=len(q)
  qs=qn;B=design(A,qs);x,it2,gap=fit(B.T@B,B.T@y,W,list(map(len,qs)),0);it+=it2
 r=B@x-y;U,ats=verify(A,y,W,qs,x);return dict(method=method,upper=U,rms=float(np.sqrt(np.mean(r*r))),objective=float(.5*r@apply(r)),iterations=it,qp_gap=gap,initial_qp_gap=initialgap,seconds=time.perf_counter()-start,atoms=int(sum(x>1e-6)),initial_atoms=pre,grid_count=sum(map(len,qs)),witness=ats)
if __name__=='__main__':
 out=[];file=P/'comparisons.json';out=json.loads(file.read_text()) if file.exists() else []
 q=sorted(set([F(str(float(v))) for v in np.geomspace(1e-8,.04,8)]+[F(i,64) for i in range(3,65)]));
 for d in ref:
  name=d['name'].removesuffix('_true_cap');z=np.load(old/'cm04_2/data'/f'{name}.npz');A,y=z['A'],z['y'];W=np.array(d['caps']);qs=[q]*len(W)
  methods=[('nonnegative_LS',lambda x:x),('sparse_cluster',lambda x:x)]
  if name.startswith('q1'):methods.append(('fixed_metric_CRE',metric(name.split('_')[1],A.shape[1]//len(W))))
  for method,op in methods:
   if any(x['name']==name and x['method']==method for x in out):continue
   r=calc(A,y,W,qs,method,op);out.append(dict(name=name,kind=d['kind'],all_rate_L=d['lower'],all_rate_U=d['upper'],**r));file.write_text(json.dumps(out,indent=2));print(name,method,r['upper'],r['atoms'],r['qp_gap'],r['seconds'],flush=True)
