import json,numpy as np
from pathlib import Path
from fractions import Fraction as F
from physical import solve
P=Path(__file__).parent
old=json.loads((P/'bench.json').read_text());results=json.loads((P/'continuum_all_rates.json').read_text()) if (P/'continuum_all_rates.json').exists() else []
for d in old:
 if not d['name'].endswith('_true_cap') or any(r['name']==d['name'] for r in results):continue
 z=np.load(P.parent/'cm04_2'/'data'/(d['name'].removesuffix('_true_cap')+'.npz'));r=solve(z['A'],z['y'],d['caps'],amin=F(0),tol=1e-7,maxiter=120,time_limit=12);r.update(name=d['name'],kind=d['kind']);results.append(r);print(r['name'],r['status'],r['lower'],r['upper'],r['seconds'],flush=True);(P/'continuum_all_rates.json').write_text(json.dumps(results,indent=2))
