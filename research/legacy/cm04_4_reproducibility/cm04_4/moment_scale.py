import sys,json,numpy as np
from pathlib import Path
P=Path(__file__).parent;sys.path.insert(0,str(P.parent/'cm04_core'));from q1 import run
from moment import opt
from production import solve
out=[]
for n in [12,24,48]:
 if n==12:
  z=np.load(P.parent/'cm04_core'/'q1_hole_300.npz');A,y=z['A'],z['y']
 else:A,y,_=run(n,'hole',300)
 a=opt(A,y,(5,5,5),tol=7e-8,limit=120);r=solve(A,y,M=(5,5,5),tol=7e-8);row=dict(n=n,rows=len(y),moment=a,spectral={k:r[k] for k in ['seconds','lower','upper','gap','status']});out.append(row);print(n,len(y),{k:a[k] for k in ['seconds','lower','upper','gap','certified','iterations','cuts']},row['spectral'],flush=True);(P/'moment_scale.json').write_text(json.dumps(out,indent=2))
