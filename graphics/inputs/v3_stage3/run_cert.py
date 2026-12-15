import sys,json
from pathlib import Path
import numpy as np
from solver import solve
P=Path(__file__).parent; old=P.parent/'v3_stage2';sys.path.insert(0,str(old/'cm04_core'))
from q1 import run
ref=json.loads((old/'cm04_5/continuum_all_rates.json').read_text())
def save(name,data): (P/name).write_text(json.dumps(data,indent=2))
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['ablation','large','bisection']);args=ap.parse_args(); fn=P/(args.stage+'.json');out=json.loads(fn.read_text()) if fn.exists() else []
 if args.stage=='ablation':
  for d in ref:
   name=d['name'].removesuffix('_true_cap');z=np.load(old/'cm04_2/data'/f'{name}.npz');A,y=z['A'],z['y']
   for mode,gn in [('joint',9),('full',9),('row_only',9),('fixed',65)]:
    if any(x['name']==name and x['mode']==mode for x in out):continue
    r=solve(A,y,d['caps'],tol=1e-7,maxiter=100,mode=mode,grid_n=gn,time_limit=12);out.append(dict(name=name,kind=d['kind'],mode=mode,grid_n=gn,nrows=len(y),**r));save('ablation.json',out);print(name,mode,r['status'],r['gap'],round(r['seconds'],3),flush=True)
 elif args.stage=='bisection':
  for d in ref:
   name=d['name'].removesuffix('_true_cap');z=np.load(old/'cm04_2/data'/f'{name}.npz');
   if any(x['name']==name for x in out):continue
   r=solve(z['A'],z['y'],d['caps'],tol=1e-7,maxiter=160,force_bisect=True,time_limit=10);out.append(dict(name=name,kind=d['kind'],nrows=len(z['y']),**r));save('bisection.json',out);print(name,r['status'],r['gap'],r['iterations'],round(r['seconds'],3),flush=True)
 else:
  W=next(d['caps'] for d in ref if d['name']=='q1_hole_0_true_cap')
  for n,steps in [(16,16),(24,16),(48,16),(64,24)]:
   for gamma in [0,300]:
    if any(x['n']==n and x['gamma']==gamma for x in out):continue
    A,y,info=run(n,'hole',gamma,steps);np.savez_compressed(P/f'large_{n}_{gamma}.npz',A=A,y=y);r=solve(A,y,W,tol=1e-7,maxiter=120,time_limit=25);out.append(dict(info,result=r));save('large.json',out);print(info,r['status'],r['gap'],r['rows'],r['seconds'],flush=True)
