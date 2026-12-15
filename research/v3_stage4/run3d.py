from pathlib import Path
import sys,json,numpy as np
P=Path(__file__).parent;sys.path.insert(0,str(P.parent/'v3_stage3'))
from solver_progress import solve
from audit import audit
from fe3d import run,W
out=[]
for n in [4,8]:
 for drive in [0,1]:
  for gamma in [0,1200]:
   name=f'hex_{n}_{drive}_{gamma}';z,info=run(n,drive,gamma);np.savez_compressed(P/(name+'.npz'),**z)
   seed=None
   if n>4:
    prev=next(x for x in out if x['n']==4 and x['drive']==drive and x['gamma']==gamma);seed=[[q for q,v in a] for a in prev['result']['atoms']]
   r=solve(z['A'],z['y'],W,tol=1e-7,maxiter=160,time_limit=12,seed=seed)
   a=audit(z['A'],z['y'],r);out.append(dict(name=name,**info,result=r,audit=a));(P/'hex_results.json').write_text(json.dumps(out,indent=2));print(name,info['rows'],r['status'],r['lower'],r['upper'],r['gap'],r['rows'],r['seconds'],a['original_primal_bound_reproduced'],a['original_dual_bound_reproduced'],flush=True)
