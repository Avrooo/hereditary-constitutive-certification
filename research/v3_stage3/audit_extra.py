from audit import audit,P,old
import json,numpy as np
from fractions import Fraction as F
from solver import g_bounds
fn=P/'audit_extra.json';out=json.loads(fn.read_text()) if fn.exists() else []
def save(name,A,y,r):
 if any(x['name']==name for x in out):return
 a=audit(A,y,r);out.append(dict(name=name,**a));fn.write_text(json.dumps(out,indent=2));print(name,a,flush=True)
for d in json.loads((P/'warm.json').read_text()):
 n=f'large_{d["n"]}_{d["gamma"]}';z=np.load(P/f'{n}.npz');save(n+'_warm',z['A'],z['y'],d['result'])
for d in json.loads((P/'large.json').read_text()):
 if d['n']!=64:continue
 n=f'large_{d["n"]}_{d["gamma"]}';z=np.load(P/f'{n}.npz');save(n+'_cold',z['A'],z['y'],d['result'])
for d in json.loads((P/'endpoint_progress.json').read_text()):
 q=F(d['q']);T=d['T'];A=np.eye(T);y=np.array([float(g_bounds(q)[0]*q**k) for k in range(T)]);save(f'endpoint_{q}_{T}',A,y,d)
