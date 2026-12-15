import json,numpy as np
from pathlib import Path
from joint import solve
P=Path(__file__).parent
out=[]
for f in sorted((P.parent/'cm02').glob('field_*.npz'))+sorted((P.parent/'cm02').glob('fixed_*.npz')):
 z=np.load(f);A,y=z['A'],z['y'];rr={}
 for mode in ['joint','full','grid']:
  rr[mode]=[solve(A,y,mode=mode,tol=1e-7,grid=129) for _ in range(3 if mode!='grid' else 1)]
  print(f.stem,mode,[(round(a['seconds'],3),a['rows'],a['columns'],a['gap']) for a in rr[mode]],flush=True)
 assert max(a['lower'] for v in rr.values() for a in v)<=min(a['upper'] for v in rr.values() for a in v)+1e-14
 out.append({'name':f.stem,'r':len(y),'results':rr});(P/'benchmark.json').write_text(json.dumps(out,indent=2))
