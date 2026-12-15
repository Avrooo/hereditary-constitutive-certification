import sys,json
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from solver_progress import solve,g_bounds
P=Path(__file__).parent;old=P.parent/'v3_stage2';out=[]
for q in [F(1,25),F(1,100),F(1,1000),F(1,1000000)]:
 for T in [2,4,8]:
  a=np.eye(T);y=np.array([float(g_bounds(q)[0]*q**k) for k in range(T)]);r=solve(a,y,[1.005],tol=1e-7,time_limit=12,maxiter=150);out.append(dict(q=str(q),T=T,**r));(P/'endpoint_progress.json').write_text(json.dumps(out,indent=2));print(q,T,r['status'],r['gap'],sum(h['action']=='safeguarded_bisection' for h in r['history']),flush=True)
