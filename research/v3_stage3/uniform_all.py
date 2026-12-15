import sys,json
from pathlib import Path
import numpy as np
from solver_progress import solve
P=Path(__file__).parent;old=P.parent/'v3_stage2';ref=json.loads((old/'cm04_5/continuum_all_rates.json').read_text());out=[]
for d in ref:
 name=d['name'].removesuffix('_true_cap');z=np.load(old/'cm04_2/data'/f'{name}.npz')
 for n in [64,128,256]:
  r=solve(z['A'],z['y'],d['caps'],tol=1e-7,mode='fixed',grid_n=n,allgrid=True,time_limit=15);out.append(dict(name=name,kind=d['kind'],grid_n=n,**r));(P/'uniform_all.json').write_text(json.dumps(out,indent=2));print(name,n,r['status'],r['gap'],r['seconds'],flush=True)
  if r['status']=='certified':break
