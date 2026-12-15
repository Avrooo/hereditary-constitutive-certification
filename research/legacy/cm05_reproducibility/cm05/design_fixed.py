import numpy as np,json,time
from pathlib import Path
from model import run
from robust import Q,W
P=Path(__file__).parent;rng=np.random.default_rng(4771);old=json.loads((P/'design.json').read_text());paths={x['name']:np.array(x['path']) for x in old['train']}
def scores(path,geom,gamma,q=Q,w=W):
 a=run(8,geom,gamma,steps=8,load=path,qs=q,ws=w)[1][:,-1];b=run(8,geom,gamma,steps=8,load=path/2,qs=q,ws=w)[1][:,-1];return np.maximum(0,abs(a-2*b)/3-1e-4)
# Train jointly over path and observation time. Choose k before observing test material.
train=[]
for name,p in paths.items():
 a=np.array([scores(p,'hole',ga) for ga in [80,200]]);s=np.min(a,axis=0);k=int(np.argmax(s));train.append(dict(name=name,k=k+1,score=float(s[k])))
best=max(train,key=lambda x:x['score']);print('design chosen',best,flush=True)
# New random paths, not used in original candidate search. Give each its own training-selected time.
held=[]
for i in range(16):
 v=[0.]
 for k in range(8):v.append(float(np.clip(v[-1]+rng.choice([-1,0,1])*.0125,-.05,.05)))
 p=np.array(v);a=np.array([scores(p,'hole',ga) for ga in [80,200]]);k=int(np.argmax(np.min(a,axis=0)));name=f'new_random_{i}';paths[name]=p;held.append(dict(name=name,k=k+1,score=float(np.min(a,axis=0)[k])))
chosen=[x for x in train if x['name'] in {best['name'],'ramp_hold','ramp_unload','reversal','two_pulse'}]+held;test=[]
for geom in ['hole','notch']:
 for gamma in [0,120,360]:
  q=np.array([[.12,.73,1],[.48,.93,1],[.21,.84,1]]);w=W*np.array([[1.1,.85,1],[.9,1.05,1],[1.15,.8,1]])
  for x in chosen:
   v=scores(paths[x['name']],geom,gamma,q,w);test.append(dict(geom=geom,gamma=gamma,name=x['name'],k=x['k'],score=float(v[x['k']-1])))
(P/'design_fixed.json').write_text(json.dumps(dict(train=train,held=held,best=best,test=test),indent=2));print('test',len(test),'linear max',max(x['score'] for x in test if x['gamma']==0));
for geom in ['hole','notch']:
 for gamma in [120,360]:
  a=[x for x in test if x['geom']==geom and x['gamma']==gamma];v=next(x['score'] for x in a if x['name']==best['name']);r=[x['score'] for x in a if x['name'].startswith('new_random')];print(geom,gamma,v,np.median(r),sum(s>0 for s in r),flush=True)
