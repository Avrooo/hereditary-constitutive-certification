import numpy as np,json,time
from pathlib import Path
from model import run
from robust import Q,W,CAP
P=Path(__file__).parent;rng=np.random.default_rng(842)
# Equal duration, amplitude and actuator increment limits. Every path starts at zero.
paths={'ramp_hold':np.r_[0,.0125,.025,.0375,.05,.05,.05,.05,.05], 'ramp_unload':np.r_[0,.0125,.025,.0375,.05,.0375,.025,.0125,0], 'reversal':np.r_[0,.0125,.025,.0375,.025,.0125,0,-.0125,-.025], 'two_pulse':np.r_[0,.0125,.025,.0125,0,.0125,.025,.0375,.05]}
for i in range(40):
 v=[0.]
 for k in range(8):v.append(float(np.clip(v[-1]+rng.choice([-1,0,1])*.0125,-.05,.05)))
 paths[f'random_{i:02d}']=np.array(v)
# Select a finite candidate using two amplitude pairs; lower bound after force uncertainty (1e-4 each).
def score(path,geom,gamma,q=Q,w=W,n=8):
 a=run(n,geom,gamma,steps=8,load=path,qs=q,ws=w)[1][:,-1];b=run(n,geom,gamma,steps=8,load=path/2,qs=q,ws=w)[1][:,-1];d=abs(a-2*b)/3;return float(max(0,d.max()-1e-4)),int(d.argmax()+1)
train=[];start=time.perf_counter()
for name,path in paths.items():
 a=[score(path,'hole',ga) for ga in [80,200]];train.append(dict(name=name,path=path.tolist(),scores=[x[0] for x in a],worst=min(x[0] for x in a)))
# Don't use test outcomes for design selection.
best=max(train,key=lambda x:x['worst']);names=list(dict.fromkeys([best['name'],'ramp_hold','ramp_unload','reversal','two_pulse']+ [f'random_{i:02d}' for i in range(12)]));test=[]
for geom in ['hole','notch']:
 for gamma in [0,120,360]:
  q=np.array([[.12,.73,1],[.48,.93,1],[.21,.84,1]]);w=W*np.array([[1.1,.85,1],[.9,1.05,1],[1.15,.8,1]])
  for name in names:
   s,k=score(paths[name],geom,gamma,q,w,8);test.append(dict(geom=geom,gamma=gamma,name=name,score=s,index=k))
(P/'design.json').write_text(json.dumps(dict(train=train,best=best,test=test,seconds=time.perf_counter()-start),indent=2));print('best',best,'train seconds+test',time.perf_counter()-start);print('tests',len(test),'max linear',max(x['score'] for x in test if not x['gamma']));
for geom in ['hole','notch']:
 for gamma in [120,360]:
  a=[x for x in test if x['geom']==geom and x['gamma']==gamma];print(geom,gamma,[(x['name'],x['score']) for x in a[:5]],'random med',np.median([x['score'] for x in a if x['name'].startswith('random')]))
