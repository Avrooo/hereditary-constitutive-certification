"""Independent integer residual replay and alternative support partition.
The support replay shares the rational logarithm and interval enclosure formulas;
it is not an independent derivation of those formulas."""
import json,sys,time
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from solver import S,f_bounds,g_bounds,support
P=Path(__file__).parent;old=P.parent/'v3_stage2'
def audit(A,y,r):
 W=list(map(lambda v:F(str(v)),r['caps']));T=A.shape[1]//len(W);ai=np.rint(A*S).astype(np.int64);yi=np.rint(y*S).astype(np.int64);M=10**12
 assert np.max(abs(A-ai/S))<1/S and np.max(abs(y-yi/S))<1/S
 atoms=[[(F(q),F(v)) for q,v in z] for z in r['atoms']];mass=[sum(v*f_bounds(q)[1] for q,v in z) for z in atoms];assert all(m<=w for m,w in zip(mass,W));m=[sum((v*q**i for q,v in z),F(0)) for z in atoms for i in range(T)];mi=[round(v*M) for v in m];er=[abs(v-F(w,M)) for v,w in zip(m,mi)];
 # independent Python arbitrary-precision integer products over every row.
 # Bound rounding contribution row-wise, with global max error per family.
 err=max(er);ar=0;mx=0
 for row,v in zip(ai,yi):
  b=list(map(int,row));mx=max(mx,abs(int(v)*M-sum(a*w for a,w in zip(b,mi))));ar=max(ar,sum(map(abs,b)))
 U=F(mx,S*M)+F(ar,S)*err
 # Replayed bound may differ very slightly due to independent summation; if needed report a revised enclosure.
 L=F(0);sup=None;d=r['dual']
 if d:
  ix=d['indices'];w=d['w'];den=d['den'];assert sum(map(abs,w))<=den;cd=S*den;nz=[(i,int(v)) for i,v in zip(ix,w) if v];p=[F(sum(v*int(ai[i,k]) for i,v in nz),cd) for k in range(A.shape[1])];wy=F(sum(v*int(yi[i]) for i,v in nz),cd)
  sup=sum(W[j]*support(p[j*T:(j+1)*T],F(1,10**10)/sum(W),[F(i,16) for i in range(17)],F(0),limit=3000)[0] for j in range(len(W)));L=max(F(0),wy-sup)
 assert L<=U
 rounding=F(r['rounding']);lo=max(F(0),L-rounding);hi=U+rounding;oldlo=F(r['rounded_lower']);oldhi=F(r['rounded_upper']);assert max(L,oldlo)<=min(U,oldhi)+F(1,10**10)
 return dict(rows=len(y),primal_replay_upper=float(hi),dual_replay_lower=float(lo),gap=float(hi-lo),original_upper=float(oldhi+rounding),original_lower=float(max(F(0),oldlo-rounding)),primal_cap_verified=True,all_rate_replay=True,original_primal_bound_reproduced=U<=oldhi,original_dual_bound_reproduced=L>=oldlo,overlap=True)
if __name__=='__main__':
 out=[];fn=P/'audit.json';out=json.loads(fn.read_text()) if fn.exists() else []
 for r in json.loads((P/'ablation.json').read_text()):
  if r['mode']!='joint' or any(x['name']==r['name'] for x in out):continue
  z=np.load(old/'cm04_2/data'/f'{r["name"]}.npz');a=audit(z['A'],z['y'],r);out.append(dict(name=r['name'],**a));fn.write_text(json.dumps(out,indent=2));print(r['name'],a,flush=True)
 for d in json.loads((P/'large.json').read_text()):
  name=f'large_{d["n"]}_{d["gamma"]}';
  if any(x['name']==name for x in out):continue
  z=np.load(P/f'{name}.npz');a=audit(z['A'],z['y'],d['result']);out.append(dict(name=name,**a));fn.write_text(json.dumps(out,indent=2));print(name,a,flush=True)
