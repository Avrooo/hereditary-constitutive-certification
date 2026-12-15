from q1 import run
from joint import solve
from pathlib import Path
import json
out=[]
for gamma in [0,300]:
 A,y,info=run(64,'hole',gamma,steps=24);r=solve(A,y,M=(5,5,5),tol=1e-7,maxiter=100);out.append(dict(info,result=r));print(info,{k:r[k] for k in ['lower','upper','gap','rows','columns','seconds','resolved_gap']},flush=True);(Path(__file__).parent/'scale.json').write_text(json.dumps(out,indent=2))
