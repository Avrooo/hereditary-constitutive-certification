import sys,json,time
from pathlib import Path
P=Path(__file__).parent
sys.path.insert(0,str(P.parent/'cm04_core'));from q1 import run
sys.path.insert(0,str(P.parent/'cm04_3'));from production import solve
A,y,info=run(84,'hole',300,steps=24);print('assembled',info,flush=True)
r=solve(A,y,M=(5,5,5),tol=7e-8,maxiter=120); print({k:r[k] for k in ['status','lower','upper','gap','rows','columns','seconds','raw_lower','raw_upper']},flush=True)
(P/'large.json').write_text(json.dumps(dict(info=info,result=r),indent=2))
