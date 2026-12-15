import sys,json
from pathlib import Path
import numpy as np
from solver_progress import solve
P=Path(__file__).parent;old=P.parent/'v3_stage2';ref={d['name'].removesuffix('_true_cap'):d for d in json.loads((old/'cm04_5/continuum_all_rates.json').read_text())};out=[]
for name in ['fixed_hole_300','fixed_notch_300','field_hole_linear','field_notch_linear']:
 z=np.load(old/'cm04_2/data'/f'{name}.npz');r=solve(z['A'],z['y'],ref[name]['caps'],tol=1e-7,force_bisect=True,maxiter=160,time_limit=15);out.append(dict(name=name,**r));(P/'guard_check.json').write_text(json.dumps(out,indent=2));print(name,r['status'],r['gap'],sum(h['action']=='safeguarded_bisection' for h in r['history']),flush=True)
