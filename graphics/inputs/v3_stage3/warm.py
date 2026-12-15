import sys,json,time
from pathlib import Path
import numpy as np
from solver_progress import solve
P=Path(__file__).parent;old=P.parent/'v3_stage2';sys.path.insert(0,str(old/'cm04_core'));from q1 import run
base=json.loads((P/'large.json').read_text());W=base[0]['result']['caps'];out=[]
for n,steps in [(64,24),(84,24)]:
 for gamma in [0,300]:
  if n==64 and gamma==300:continue
  name=f'large_{n}_{gamma}.npz';fn=P/name
  if fn.exists():z=np.load(fn);A,y=z['A'],z['y'];info={k:v for k,v in next(d for d in base if d['n']==n and d['gamma']==gamma).items() if k!='result'}
  else:A,y,info=run(n,'hole',gamma,steps);np.savez_compressed(fn,A=A,y=y)
  prev=next(d for d in reversed(out+base) if d['n']<n and d['gamma']==gamma and d['result']['status']=='certified');seed=[[q for q,v in z] for z in prev['result']['atoms']];r=solve(A,y,W,tol=1e-7,maxiter=150,time_limit=45,seed=seed);out.append(dict(info,seed_mesh=prev['n'],result=r));(P/'warm.json').write_text(json.dumps(out,indent=2));print(n,gamma,len(y),r['status'],r['gap'],r['rows'],r['seconds'],flush=True)
