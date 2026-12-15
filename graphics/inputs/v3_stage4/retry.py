from pathlib import Path
import sys,json,numpy as np
P=Path(__file__).parent;sys.path.insert(0,str(P.parent/'v3_stage3'))
from solver_progress import solve
from audit import audit
from fe3d import W
out=[]
for name in ['hex_4_0_0','hex_8_0_0']:
 z=np.load(P/(name+'.npz'));r=solve(z['A'],z['y'],W,tol=1e-7,maxiter=200,time_limit=25);a=audit(z['A'],z['y'],r);out.append(dict(name=name,result=r,audit=a));(P/'retry.json').write_text(json.dumps(out,indent=2));print(name,r['status'],r['gap'],r['upper'],r['rows'],r['seconds'],flush=True)
