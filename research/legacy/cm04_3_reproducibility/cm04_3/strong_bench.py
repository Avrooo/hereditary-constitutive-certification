import sys,json,time,numpy as np
from pathlib import Path
P=Path(__file__).parent
sys.path.insert(0,str(P.parent/'cm04_core'));from q1 import run
from production import solve
out=[]
# independently selectable same-tolerance full-row adaptive and joint adaptive, and full-row bisection-only comparator.
for name in ['fixed_hole_300','field_hole_nonlinear','field_notch_linear','q1_hole_300']:
 z=np.load(P.parent/'cm04_2'/'data'/f'{name}.npz');A,y=z['A'],z['y'];M=(5,)* (3 if name.startswith('q1') else 2)
 for mode,root in [('joint',True),('full',True),('full',False)]:
  rs=[]
  for rep in range(3):
   a=solve(A,y,M=M,mode=mode,root_acceleration=root,maxiter=150);rs.append(a)
  o=dict(name=name,rows=len(y),mode=mode,root=root,median_seconds=float(np.median([r['seconds'] for r in rs])),certified=sum(r['resolved_gap'] for r in rs),raw_gap_max=max(r['raw_upper']-r['raw_lower'] for r in rs),reps=rs);out.append(o);print(name,mode,root,o['median_seconds'],o['certified'],o['raw_gap_max'],flush=True);(P/'strong.json').write_text(json.dumps(out,indent=2))
# fresh 14,544-equation continuum case, 2 comparisons (single run each)
A,y,info=run(24,'hole',300,steps=16)
for mode in ['joint','full']:
 a=solve(A,y,M=(5,5,5),mode=mode,maxiter=150);out.append(dict(name='new_n24_hole_300',rows=len(y),mode=mode,root=True,median_seconds=a['seconds'],certified=int(a['resolved_gap']),raw_gap_max=a['raw_upper']-a['raw_lower'],reps=[a]));print('new',len(y),mode,a['seconds'],a['status'],a['gap'],flush=True);(P/'strong.json').write_text(json.dumps(out,indent=2))
