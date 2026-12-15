import sys,json,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).parent;sys.path.insert(0,str(P.parent/'v3_stage2'/'cm04_core'));from q1 import run
for d in json.loads((P/'large.json').read_text())+json.loads((P/'warm.json').read_text()):
 n,gamma,steps=d['n'],d['gamma'],d['steps'];fn=P/f'large_{n}_{gamma}.npz'
 if fn.exists():continue
 A,y,info=run(n,'hole',gamma,steps);np.savez_compressed(fn,A=A,y=y);print(fn.name,info,flush=True)
