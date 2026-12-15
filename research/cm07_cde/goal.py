"""Goal-specific Volterra enclosure, known separable linear law. Exact solution only in audit."""
import sys,json,csv
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache
P=Path(__file__).resolve().parent; B=P.parent/'cm07_b';sys.path.insert(0,str(B))
from base import c_bounds,projected,weights,W,expneg
import numpy as np
S=10**18

def out(a,b):return F(a*S//1,S),F(-((-b*S)//1),S)
@lru_cache(None)
def m(nt,j):
 l=h=F(1)
 for r,w in [(F(3,10),F(1,2)),(F(2),F(1))]:
  a,b=expneg(r*F(j,nt));c,d=expneg(r*F(j+1,nt));l+=w*nt/r*(a-d);h+=w*nt/r*(b-c)
 return out(l,h)

def mul(a,b):
 v=[x*y for x in a for y in b];return min(v),max(v)

def aux(N):
 # Given prescribed load f(t), |f''|<=5; f'(0)=0, equilibrium modulus=1.
 # Thus |p''|<=5 by differentiating the scalar equilibrium equation.
 M=F(5); d=F(3,2)*M/(8*N*N);m0=m(N,0);ms=[m(N,j) for j in range(N)]; cs=[(max(F(0),a[0]-b[1]),max(F(0),a[1]-b[0])) for a,b in zip(ms,ms[1:])];z=[(F(0),F(0))]
 for k in range(1,N+1):
  l,h=out(*c_bounds(F(k,N)));l-=d;h+=d
  for i in range(1,k):
   a,b=mul(cs[k-i-1],z[i]);l+=a;h+=b
  v=[a/b for a in (l,h) for b in m0];z.append(out(min(v),max(v)))
 return z,M/(8*N*N)

def audit(N=128):
 z,inter=aux(N);assert all(l<=F(k,N)**2<=u for k,(l,u) in enumerate(z));rows=[]
 for f in sorted(B.glob('fe_*_0.npz')):
  a=np.load(f);n=int(a['n']);nt=int(a['nt']); assert N%nt==0;p=projected(a['U'],weights(n));
  # Exact rational PL interpolation of original mechanical history onto auxiliary nodes.
  err=[]
  for k,(l,u) in enumerate(z):
   t=F(k*nt,N);j=min(nt-1,int(t));s=t-j;v=[(1-s)*p[j][i]+s*p[j+1][i] for i in range(2)];err.append([(l-q,u-q) for q in v])
  for lab,ks in [('terminal',[N]),('four_times',[N//4,N//2,3*N//4,N])]:
   eta=W*(max(max(abs(err[k][i][0]-err[j][i][1]),abs(err[k][i][1]-err[j][i][0])) for k in ks for j in range(k+1) for i in range(2))+inter)
   # audit with exact p(t)=t² at endpoints and interpolation defect M_exact=2, not input to estimate
   actual=W*(max(abs(F(k,N)**2-((1-F(k*nt,N)%1)*p[min(nt,int(F(k*nt,N)))][i]+(F(k*nt,N)%1)*p[min(nt,int(F(k*nt,N))+1)][i])-(F(j,N)**2-((1-F(j*nt,N)%1)*p[min(nt,int(F(j*nt,N)))][i]+(F(j*nt,N)%1)*p[min(nt,int(F(j*nt,N))+1)][i]))) for k in ks for j in range(k+1) for i in range(2))+F(1,4*N*N))
   assert actual<=eta
   record=json.load(open(B/f'cert_forward_{lab}_0_{n}_{nt}_joint_9_10000000.json'));dl=F(record['exact']['dl']);du=F(record['exact']['du']);cl=max(F(0),dl-eta);cu=du+eta;assert cl<=0<=cu
   rows.append(dict(n=n,nt=nt,observations=lab,aux_steps=N,goal_allowance=float(eta),reference_lag_upper=float(actual),continuum_lower=float(cl),continuum_upper=float(cu),decision='compatible' if cu<=F(1,10) else 'unresolved',aux_projection_width=float(max(u-l for l,u in z))))
 with open(P/'goal_results.csv','w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('auxiliary nodes',N+1,'certified; goal cases',len(rows),'compatible',sum(r['decision']=='compatible' for r in rows));print(*rows,sep='\n')
 (P/'goal_auxiliary_bounds.json').write_text(json.dumps({'N':N,'projection_bounds':[[str(l),str(u)] for l,u in z],'between_node_bound':str(inter)},indent=2))
if __name__=='__main__':audit()
