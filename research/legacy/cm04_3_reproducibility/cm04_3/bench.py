from production import solve
import numpy as np,json
from pathlib import Path
P=Path(__file__).parent
out=[]
for f in sorted((P.parent/'cm04_2'/'data').glob('*.npz')):
 z=np.load(f);M=(5,5,5) if f.stem.startswith('q1') else (5,5)
 for mode in ['joint','full','grid']:
  a=solve(z['A'],z['y'],M=M,mode=mode,maxiter=100);a.update(name=f.stem,mode=mode,n=len(z['y']));out.append(a);print(f.stem,mode,a['status'],a['gap'],a['seconds'],flush=True);(P/'bench.json').write_text(json.dumps(out,indent=2))
