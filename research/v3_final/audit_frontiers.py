import json,sys
from pathlib import Path
from fractions import Fraction as F
import numpy as np
P=Path(__file__).resolve().parent; root=P.parent/'v3_stage2';sys.path.insert(0,str(P.parent/'v3_stage3'))
from solver import f_bounds,support
S=10**10;M=10**14
out=[]
for d in json.loads((root/'v3_frontier.json').read_text()):
 z=np.load(root/'cm04_2/data'/f'{d["name"]}.npz');A,y=z['A'],z['y'];W=list(map(lambda x:F(str(x)),d['reference_caps']));T=A.shape[1]//len(W);e=F(str(d['epsilon']));ai=np.rint(A*S).astype(np.int64);yi=np.rint(y*S).astype(np.int64)
 assert np.max(abs(A-ai/S))<1/S and np.max(abs(y-yi/S))<1/S
 atoms=[[(F(q),F(v)) for q,v in a] for a in d['witness']['atoms']];assert all(0<q<=1 and v>=0 for a in atoms for q,v in a)
 alpha=F(d['witness']['alpha_upper']);assert all(sum(v*f_bounds(q)[1] for q,v in a)<=alpha*w for a,w in zip(atoms,W))
 mom=[sum((v*q**k for q,v in a),F(0)) for a in atoms for k in range(T)];mi=[round(v*M) for v in mom];err=max(abs(v-F(n,M)) for v,n in zip(mom,mi));mx=ar=0
 for row,v in zip(ai,yi):
  b=list(map(int,row));mx=max(mx,abs(int(v)*M-sum(a*w for a,w in zip(b,mi))));ar=max(ar,sum(map(abs,b)))
 U=F(mx,S*M)+F(ar,S)*err+(1+alpha*T*sum(W))/S;assert U<=e
 du=d['dual'];den=du['denominator'];ix=du['indices'];ww=du['weights'];assert sum(map(abs,ww))<=den
 coeff=[F(sum(int(w)*int(ai[i,k]) for i,w in zip(ix,ww)),S*den) for k in range(A.shape[1])];wy=F(sum(int(w)*int(yi[i]) for i,w in zip(ix,ww)),S*den)
 h=sum(W[j]*support(coeff[j*T:(j+1)*T],F(1,10**10)/sum(W),[F(i,16) for i in range(17)],F(0),limit=3000)[0] for j in range(len(W)))
 lo=max(F(0),(wy-e-F(1,S))/(h+T*sum(W)/S));old=F(du['alpha_lower']);assert lo<=alpha and alpha-lo<=F(2,1000)
 row=dict(case=d['name'],epsilon=float(e),replayed_lower=float(lo),replayed_upper=float(alpha),replayed_gap=float(alpha-lo),witness_residual=float(U),saved_lower_reproduced=lo>=old,physical_caps_verified=True,lower_exact=str(lo),upper_exact=str(alpha));out.append(row);print(row['case'],row['epsilon'],row['replayed_gap'],row['saved_lower_reproduced'],flush=True)
(P/'frontier_replay.json').write_text(json.dumps(out,indent=2))
