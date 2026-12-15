import sys,json
from pathlib import Path
P=Path(__file__).parent
sys.path.insert(0,str(P.parent/'cm04_core'));from q1 import run
from production import solve
A,y,info=run(84,'hole',300,steps=24);print('assembled',info,flush=True)
a=solve(A,y,M=(5,5,5),maxiter=120);print({k:a[k] for k in ['status','lower','upper','gap','rows','columns','seconds','raw_lower','raw_upper']},flush=True);(P/'scale.json').write_text(json.dumps(dict(info,result=a),indent=2))
