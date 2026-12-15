"""Exact fixed-probe transfer using manufactured antiplane FE solutions."""
from fractions import Fraction as F
from math import factorial
from pathlib import Path
import sys,csv,json
import numpy as np
import sympy as sp
from forward import run as forward
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'dependencies/v3_stage3'))
from solver_progress import solve
x,y=sp.symbols('x y');phi=x*(1-x)*y*(1-y);vs=[phi,phi*(x-sp.Rational(1,2))**2]
def rat(z):return F(int(z.p),int(z.q))
def integral(expr):return rat(sp.integrate(sp.integrate(sp.expand(expr),(x,0,1)),(y,0,1)))
grad=sp.Matrix([sp.diff(phi,x),sp.diff(phi,y)])
A=[integral(grad.dot(sp.Matrix([sp.diff(v,x),sp.diff(v,y)]))) for v in vs]
B=[integral(grad.dot(grad)*grad.dot(sp.Matrix([sp.diff(v,x),sp.diff(v,y)])))/a for v,a in zip(vs,A)]
W=F(4);times=[F(1,4),F(1,2),F(3,4),F(1)]
def expneg(a):
 assert 0<=a<=2
 terms=[a**k/F(factorial(k)) for k in range(41)];s=sum(terms);tail=terms[-1]*a/41/(1-a/42)
 return 1/(s+tail),1/s

def c_bounds(t):
 l=h=t*t
 for r,m in [(F(3,10),F(1,2)),(F(2),F(1))]:
  a,b=expneg(r*t);l+=2*m*(t/r+(a-1)/r**2);h+=2*m*(t/r+(b-1)/r**2)
 return l,h

def targets(t,gamma):
 l,h=c_bounds(t);return [(l+gamma*b*t**6,h+gamma*b*t**6) for b in B]

def hat_moments(n,maxpow):
 out=[]
 for i in range(n+1):
  z=[]
  for k in range(maxpow+1):
   def integ(a,b,c,d):return c*(b**(k+2)-a**(k+2))/(k+2)+d*(b**(k+1)-a**(k+1))/(k+1)
   z.append((integ(F(i-1,n),F(i,n),F(n),F(1-i)) if i else F(0))+(integ(F(i,n),F(i+1,n),-F(n),F(i+1)) if i<n else F(0)))
  out.append(z)
 return out

def weights(n):
 pol=[sp.Poly(-sp.diff(v,x,2)-sp.diff(v,y,2),x,y) for v in vs];hm=hat_moments(n,max(max(p.degree(x),p.degree(y)) for p in pol));out=[]
 for p,a in zip(pol,A):
  terms=[(i,j,rat(c)/a) for (i,j),c in p.terms()]
  out.append([sum(c*hm[ix][i]*hm[iy][j] for i,j,c in terms) for iy in range(n+1) for ix in range(n+1)])
 return out

def projected(U,ww):
 return [[sum(F.from_float(float(u))*v for u,v in zip(row,w) if u and v) for w in ww] for row in U]

def exact_reference(gamma):
 l,h=c_bounds(F(1));mid=gamma*(B[0]+B[1])/2
 assert 0<=l+mid<=h+mid<=W
 return abs(gamma*(B[0]-B[1]))/2

def make_system(proj,nt,ts,gamma):
 mat=[];yb=[]
 for t in ts:
  k=int(t*nt);assert F(k,nt)==t and k>0
  for i in range(2):mat.append([proj[k-s][i]-proj[k-s-1][i] if s<k else F(0) for s in range(nt)])
  yb.extend(targets(t,gamma))
 return mat,yb

def run_case(n,nt,gamma):
 U,stat=forward(n,nt,float(gamma));ww=weights(n);p=projected(U,ww);assert all(v==0 for v in p[0]);np.savez_compressed(P/f'fe_{n}_{nt}_{gamma}.npz',U=U,projection=np.array(p,float),n=n,nt=nt,gamma=gamma)
 E=[max(abs(row[i]-F(k,nt)**2) for k,row in enumerate(p)) for i in range(2)];Et=F(1,4*nt**2);Eend=[abs(p[-1][i]-1) for i in range(2)]
 eta=W*(2*max(E)+Et);eta_end=W*max(Eend[i]+E[i]+Et for i in range(2))
 out=[]
 for lab,ts,err in [('terminal',[F(1)],eta_end),('four_times',times,eta)]:
  mat,yb=make_system(p,nt,ts,gamma);aa=np.array(mat,float);ym=[(a+b)/2 for a,b in yb];yy=np.array(ym,float)
  da=max(abs(F.from_float(float(aa[i,j]))-mat[i][j]) for i in range(len(mat)) for j in range(nt));dy=max(max(abs(F.from_float(float(v))-a),abs(F.from_float(float(v))-b)) for v,(a,b) in zip(yy,yb));assembly=dy+W*nt*da
  r=solve(aa,yy,[float(W)],tol=1e-7,maxiter=100,mode='full',time_limit=5)
  dl=max(F(0),F(r['rounded_lower'])-F(r['rounding'])-assembly);du=F(r['rounded_upper'])+F(r['rounding'])+assembly
  cl=max(F(0),dl-err);cu=du+err;ref=exact_reference(gamma) if lab=='terminal' else None
  if ref is not None:assert cl<=ref<=cu
  dec=lambda l,u:'compatible' if u<=F(1,10) else 'incompatible' if l>F(1,10) else 'unresolved'
  row=dict(n=n,nt=nt,gamma=gamma,observations=lab,projection_node_error=float(max(E)),temporal_projection_bound=float(Et),transfer_error=float(err),assembly_error=float(assembly),discrete_lower=float(dl),discrete_upper=float(du),continuum_lower=float(cl),continuum_upper=float(cu),reference=None if ref is None else float(ref),decision_tolerance=.1,discrete_decision=dec(dl,du),continuum_decision=dec(cl,cu),solver_status=r['status'],gap=r['gap'],forward_H1_error=stat['max_H1_error'],forward_residual=stat['equilibrium'])
  record=dict(row=row,exact={k:str(v) for k,v in [('discrete_lower',dl),('discrete_upper',du),('continuum_lower',cl),('continuum_upper',cu),('transfer_error',err),('assembly_error',assembly)]},matrix=[[str(v) for v in a] for a in mat],target_bounds=[[str(a),str(b)] for a,b in yb],projection=[[str(v) for v in a] for a in p],solver=r,forward_stats=stat)
  (P/f'cert_{n}_{nt}_{gamma}_{lab}.json').write_text(json.dumps(record,indent=2));out.append(row);print(json.dumps(row),flush=True)
 return out

if __name__=='__main__':
 print('A=',A,'B=',B,'exact terminal discrepancy',exact_reference(20),flush=True)
 rows=[]
 for n,nt in [(4,4),(8,8),(16,16),(16,4),(4,16),(24,16)]:
  for gamma in [0,20]:
   rows+=run_case(n,nt,gamma)
   with open(P/'results.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('Completed',len(rows),flush=True)
