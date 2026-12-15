import sys,json,time
from pathlib import Path
P=Path(__file__).parent;sys.path.insert(0,str(P.parent/'cm04_core'));from q1 import run
from moment import opt
from production import solve
A,y,info=run(84,'hole',300,steps=24);print('assembled',info,flush=True)
rows=[]
for i in range(3):
 a=opt(A,y,(5,5,5),tol=7e-8,limit=160);r=solve(A,y,M=(5,5,5),tol=7e-8,maxiter=120);row=dict(moment=a,spectral={k:r[k] for k in ['seconds','lower','upper','gap','status','raw_lower','raw_upper','rows','columns']});rows.append(row);print(i,{k:a[k] for k in ['seconds','lower','upper','gap','certified','iterations','cuts','rows']},row['spectral'],flush=True);(P/'large_compare.json').write_text(json.dumps(dict(info=info,results=rows),indent=2))
