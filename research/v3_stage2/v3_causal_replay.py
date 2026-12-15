import sys,json,numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'cm04_4'));from causal import run
out=[]
for name,g in [('fixed_hole_300',2),('fixed_notch_300',2),('q1_hole_300',3),('q1_notch_300',3),('field_hole_nonlinear',2),('field_notch_nonlinear',2)]:
 z=np.load(P/'cm04_2/data'/f'{name}.npz');r=run(z['A'],z['y'],g);r['name']=name;out.append(r);print(name,r['exact_lower'],r['seconds'],flush=True)
(P/'v3_causal_replay.json').write_text(json.dumps(out,indent=2))
