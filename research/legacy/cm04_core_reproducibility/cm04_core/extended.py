import numpy as np,json
from pathlib import Path
from q1 import run
from joint import solve,upper,S,F
P=Path(__file__).parent
# Matched-gap full-row comparison on anisotropic models. Includes one large case.
res=[]
for n,geo,gamma in [(12,'hole',0),(12,'hole',300),(12,'notch',0),(12,'notch',300),(24,'hole',300)]:
 A,y,info=run(n,geo,gamma);methods={}
 for mode in ['joint','full']:
  methods[mode]=solve(A,y,M=(5,5,5),mode=mode,tol=1e-7,maxiter=60)
  a=methods[mode];print(n,geo,gamma,mode,a['seconds'],a['gap'],a['rows'],a['columns'],flush=True)
 assert max(v['lower'] for v in methods.values())<=min(v['upper'] for v in methods.values())+1e-14
 res.append(dict(info,methods=methods));(P/'extended.json').write_text(json.dumps(res,indent=2))
