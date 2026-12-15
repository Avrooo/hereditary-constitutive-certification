"""V3-A2. Classify archived FE data and constructed observation-level controls.
Grid lower verified by exact support on the selected finite grid. Signed controls
are observation-system constructions, not new forward FE simulations.
"""
import sys,json
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
P=Path(__file__).resolve().parent
sys.path[:0]=[str(P/'cm04_5'),str(P/'cm04_3')]
from physical import f_bounds,g_bounds,evalp
from production import S,upper
EPS=F(1,100000);X=10**12

def grid_lower(A,y,W):
 W=list(map(lambda v:F(str(v)),W));G=len(W);R,C=A.shape;T=C//G;ai=np.rint(A*S).astype(np.int64);yi=np.rint(y*S).astype(np.int64);a=ai/S;b=yi/S
 q=[F(1,2),F(1)];B=np.hstack([a[:,j*T:(j+1)*T]@(np.array(list(map(float,q)))[None,:]**np.arange(T)[:,None]) for j in range(G)])
 N=B.shape[1];M=np.zeros((G,N+1))
 for j in range(G):M[j,2*j:2*j+2]=[float(f_bounds(x)[1]) for x in q]
 r=linprog(np.r_[np.zeros(N),1],A_ub=np.vstack([np.c_[B,-np.ones(R)],np.c_[-B,-np.ones(R)],M]),b_ub=np.r_[b,-b,list(map(float,W))],bounds=(0,None),method='highs');assert r.success
 w=np.rint((r.ineqlin.marginals[:R]-r.ineqlin.marginals[R:2*R])*X).astype(np.int64);nz=np.flatnonzero(w);den=max(X,sum(abs(int(w[i])) for i in nz));p=[F(sum(int(w[i])*int(ai[i,k]) for i in nz),S*den) for k in range(C)];wy=F(sum(int(w[i])*int(yi[i]) for i in nz),S*den)
 sup=sum(W[j]*max([F(0)]+[max(evalp(p[j*T:(j+1)*T],x)*v for v in g_bounds(x)) for x in q]) for j in range(G));err=F(1,10**10)*(1+T*sum(W));L=max(F(0),wy-sup-err)
 return dict(lower=float(L),lower_exact=str(L),grid=['1/2','1'],dual_indices=nz.tolist(),dual_weights=[int(w[i]) for i in nz],dual_denominator=den)

def signed_control(A,G):
 R,C=A.shape;T=C//G;n=R//T;ai=np.rint(A*S).astype(np.int64);a=ai/S
 # At first time only zeroth moment contributes. Look for a row with common sign.
 c=ai[:n,::T];ids=np.flatnonzero((np.all(c>=0,axis=1)|np.all(c<=0,axis=1)) & (np.max(abs(c),axis=1)>0))
 if not len(ids):return dict(status='no_constructed_control')
 i=int(ids[np.argmax(np.sum(abs(c[ids]),axis=1))]);sgn=1 if sum(c[i])>0 else -1
 # negative transformed atom at q=1 in each family. Exact generated observation y=A m on rounded system.
 m=[F(-1) for _ in range(C)];yn=-ai.sum(axis=1);L=F(-sgn*int(yn[i]),S);assert L>0
 # w=-sgn e_i: support of every positive measure <=0; signed witness exact.
 assert all(-sgn*int(ai[i,k])<=0 for k in range(C))
 return dict(status='verified_rounded_observation_control',lower=float(L),lower_exact=str(L),row=i,dual_sign=-sgn,signed_moments='all -1',architecture_residual=0)

if __name__=='__main__':
 old=json.loads((P/'cm04_5/continuum_all_rates.json').read_text());causal={r['name']:r for r in json.loads((P/'cm04_4/causal.json').read_text())};front={r['name']:r for r in json.loads((P/'v3_frontier.json').read_text()) if r['epsilon']==float(EPS)};out=[]
 for d in old:
  name=d['name'].removesuffix('_true_cap');z=np.load(P/'cm04_2/data'/f'{name}.npz');A,y=z['A'],z['y'];r=dict(name=name,kind=d['kind'],rows=len(y),archived_physical_upper=d['upper'],archived_physical_lower=d['lower'],archived_architecture_lower=causal[name]['exact_lower'])
  if d['kind']=='compatible':
   r['restricted_grid']=grid_lower(A,y,d['caps']);r['cap_90_percent_rejected']=front[name]['lower']>.9;r['minimum_scale_lower']=front[name]['lower'];r['signed_control']=signed_control(A,len(d['caps']))
  out.append(r);print(name,r.get('restricted_grid',{}).get('lower'),r.get('signed_control',{}).get('lower'),r['archived_architecture_lower'],flush=True)
 (P/'v3_hierarchy.json').write_text(json.dumps(out,indent=2))
