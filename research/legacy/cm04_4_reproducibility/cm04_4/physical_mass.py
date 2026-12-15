"""Extremal physical modulus from finite transformed moments. Floating numerical verification of analytical theorem."""
import numpy as np,json
from pathlib import Path
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import linprog
P=Path(__file__).parent

def f(q):
 q=np.asarray(q);r=np.ones_like(q);i=q!=1;r[i]=-np.log(q[i])/(1-q[i]);return r

def gauss(x,w,n):
 if n==0:return np.array([]),np.array([])
 mass=sum(w);v=np.sqrt(w/mass);prev=np.zeros_like(v);a=[];b=[];beta=0.;V=[]
 for k in range(n):
  V.append(v.copy());r=x*v-beta*prev;alpha=v@r;r-=alpha*v
  for z in V:r-=z*(z@r)
  a.append(alpha);beta=np.linalg.norm(r)
  if k<n-1:b.append(beta);prev,v=v,r/beta
 q,U=eigh_tridiagonal(a,b);return q,mass*U[0]**2

def extrema(x,w,T,a,b):
 mass=sum(w);mean=w@x
 if T%2==0:
  n=T//2;lo=gauss(x,w,n);q,v=gauss(x,w*(x-a)*(b-x),n-1);v=v/((q-a)*(b-q));rem=mass-sum(v);first=mean-v@q;wb=(first-a*rem)/(b-a);hi=(np.r_[a,q,b],np.r_[rem-wb,v,wb])
 else:
  n=T//2;q,v=gauss(x,w*(b-x),n);v=v/(b-q);lo=(np.r_[q,b],np.r_[v,mass-sum(v)]);q,v=gauss(x,w*(x-a),n);v=v/(q-a);hi=(np.r_[a,q],np.r_[mass-sum(v),v])
 return lo,hi
if __name__=='__main__':
 rng=np.random.default_rng(2026);results=[];a=.05;b=1.;grid=np.linspace(a,b,4001)
 for T in range(1,15):
  for i in range(20):
   x=rng.uniform(a,b,60);w=rng.uniform(.01,1,60);w/=sum(w);lo,hi=extrema(x,w,T,a,b);m=np.array([w@x**k for k in range(T)]);l=float(lo[1]@f(lo[0]));h=float(hi[1]@f(hi[0]));v=float(w@f(x));err=max(max(abs(np.array([ww@q**k for k in range(T)])-m)) for q,ww in [lo,hi]);tail=(1-a)**T/((T+1)*a);assert l<=v+1e-10 and v<=h+1e-10 and h-l<=tail+1e-10;assert err<1e-10;assert min(lo[1])>-1e-10 and min(hi[1])>-1e-10
   results.append(dict(T=T,lower=l,upper=h,actual=v,error=float(err),gap=h-l,tail=tail))
 # independent fixed-grid LP on low-order moment problems, include extremal nodes so LP can attain extrema
 checks=[]
 for T in range(2,7):
  x=rng.uniform(a,b,30);w=rng.uniform(.01,1,30);w/=sum(w);lo,hi=extrema(x,w,T,a,b);m=np.array([w@x**k for k in range(T)]);g=np.r_[grid,lo[0],hi[0]];B=g[None,:]**np.arange(T)[:,None];r=linprog(f(g),A_eq=B,b_eq=m,bounds=(0,None),method='highs');s=linprog(-f(g),A_eq=B,b_eq=m,bounds=(0,None),method='highs');checks.append(dict(T=T,low_error=abs(r.fun-lo[1]@f(lo[0])),high_error=abs(-s.fun-hi[1]@f(hi[0]))))
 x=np.array([.2,.8]);w=np.array([.5,.5]);lo,hi=extrema(x,w,2,a,b);example=dict(mean=.5,one_atom=float(f(np.array([.5]))[0]),two_atom=float(w@f(x)),min=float(lo[1]@f(lo[0])),max=float(hi[1]@f(hi[0])),cap_counterexample=float(f(np.array([.2]))[0]));out=dict(tests=len(results),max_moment_error=max(r['error'] for r in results),median_gaps={T:float(np.median([r['gap'] for r in results if r['T']==T])) for T in [1,2,4,6,8,10,12,14]},lp_checks=checks,example=example,results=results);(P/'physical_mass.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items() if k!='results'})
