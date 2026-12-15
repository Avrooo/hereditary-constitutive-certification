"""Causal pivot certificate (exact arithmetic on rounded observation arrays)."""
from pathlib import Path
import numpy as np,json,time,sympy as sp
from scipy.linalg import qr,solve_triangular
from fractions import Fraction as F
P=Path(__file__).parent;S=10**10

def run(A,y,g):
 start=time.perf_counter();R,d=A.shape;T=d//g;n=R//T;assert R==T*n
 ai=np.rint(A*S).astype('int64').reshape(T,n,g,T).transpose(0,1,3,2).reshape(R,T*g);yi=np.rint(y*S).astype('int64')
 a=ai/S;v=yi/S;_,_,perm=qr(a[:n,:g].T,pivoting=True,mode='economic');rows=perm[:g];idx=(np.arange(T)[:,None]*n+rows).ravel();piv=ai[idx];first=sp.Matrix(piv[:g,:g].tolist());rank=first.rank()
 if rank<g:return dict(rank=rank,g=g,T=T,status='rank_deficient')
 # exact block convolution structure, verified on all rows
 b=ai.reshape(T,n,T,g);assert all(np.array_equal(b[k,:,:k+1,:],b[:k+1,:,0,:][::-1].transpose(1,0,2)) for k in range(T));assert all(not np.any(b[k,:,k+1:,:]) for k in range(T))
 # numeric candidate ranking only; exact solve for selected witnesses
 Pm=piv/S;mf=np.linalg.solve(Pm,v[idx]);r=v-a@mf;top=np.argsort(abs(r))[-min(16,R):];blocks=[sp.Matrix(piv[k*g:(k+1)*g,:g].tolist()) for k in range(T)];inv=first.T.inv();best=sp.Rational(0);support=0
 for i in top:
  z=[sp.zeros(g,1) for _ in range(T)];col=ai[i]
  for k in reversed(range(T)):
   rhs=sp.Matrix(col[k*g:(k+1)*g].tolist())-sum((blocks[l-k].T*z[l] for l in range(k+1,T)),sp.zeros(g,1));z[k]=inv*rhs
  w={int(i):sp.Rational(1)}
  for j,c in zip(idx,[v for z0 in z for v in z0]):w[int(j)]=w.get(int(j),0)-c
  w={j:c for j,c in w.items() if c};norm=sum(abs(c) for c in w.values());
  if not norm:continue
  # independently verify exact nullspace, not merely floating residual
  assert all(sum(c*int(ai[j,k]) for j,c in w.items())==0 for k in range(T*g))
  v0=abs(sum(c*int(yi[j]) for j,c in w.items()))/(S*norm)
  if v0>best:best=v0;support=len(w)
 return dict(g=g,T=T,rank=rank,first_block_condition=float(np.linalg.cond(Pm[:g,:g])),max_pivot_innovation=float(max(abs(r))),exact_lower=float(best),support=support,seconds=time.perf_counter()-start,status='verified')
if __name__=='__main__':
 out=[]
 for f in sorted((P.parent/'cm04_2'/'data').glob('*.npz')):
  z=np.load(f);g=3 if f.name.startswith('q1') else 2
  try:r=run(z['A'],z['y'],g)
  except AssertionError:r=dict(status='non_toeplitz_or_check_failed')
  r['name']=f.stem;out.append(r);print(r,flush=True)
 (P/'causal.json').write_text(json.dumps(out,indent=2))
