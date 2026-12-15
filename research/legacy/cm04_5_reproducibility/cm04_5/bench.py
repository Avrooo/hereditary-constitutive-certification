import sys,json,numpy as np
from pathlib import Path
from scipy.optimize import brentq
from physical import solve,f_bounds,F,g_bounds
P=Path(__file__).parent
sys.path.insert(0,str(P.parent/'cm04_3'));from production import solve as oldsolve
rng=np.random.default_rng(5123);out=[]
def add(name,A,y,W,kind,known=None,baseline=False):
 r=solve(A,y,W,tol=1e-7,maxiter=120);r.update(name=name,kind=kind,R=len(y),known=known)
 if baseline:
  o=oldsolve(A,y,M=tuple(5 for _ in W),tol=7e-8);r['transformed_cap_baseline']={k:o[k] for k in ['raw_lower','raw_upper','status','seconds']}
 out.append(r);print(name,r['status'],'L U',r['lower'],r['upper'],'gap',r['gap'],'seconds',r['seconds'],'rows',r['rows'],'rates',r['rates'],flush=True);(P/'bench.json').write_text(json.dumps(out,indent=2));return r
x=brentq(lambda e:(1-e)*(-np.log((.2+e)/(1-e))/(1-(.2+e)/(1-e)))-1.5,0,.2)
r=add('Jensen_example',np.eye(2),np.array([1.,.2]),[1.5],'insufficient_cap',x,True);assert r['lower']<=x<=r['upper']
for T in [3,6,10]:
 for i in range(4):
  q=np.r_[.05,1.,rng.uniform(.05,1.,8)];mu=rng.uniform(.1,1.,len(q));mu/=sum(mu);g=np.array([float(g_bounds(F(str(v)))[0]) for v in q]);m=np.array([(mu*g)@q**k for k in range(T)]);A=np.r_[np.eye(T),rng.normal(size=(2*T,T))];y=A@m
  for kind,W in [('compatible',1.005),('insufficient_cap',.8*m[0])]:
   add(f'synth_T{T}_{i}_{kind}',A,y,[W],kind,0 if kind=='compatible' else None)
def f(q):return np.array([float(f_bounds(F(str(x)))[0]) for x in q])
qg=np.array([.22,.69,1]);wg=np.array([.8,.4,.7]);qk=np.array([.38,.87,1]);wk=np.array([1.,.4,1.2]);W2=np.array([wg@f(qg),wk@f(qk)])
q=np.linspace(.07,.98,80);wg0=np.exp(-((q-.55)/.25)**2);wk0=np.exp(-((q-.77)/.19)**2);WB=np.array([1.2*(wg0@f(q))/wg0.sum()+.7,1.4*(wk0@f(q))/wk0.sum()+1.2])
W3=np.array([np.array([.65,.45,.8])@f([.19,.64,1]),np.array([.7,.4,1.2])@f([.36,.88,1]),np.array([.5,.3,.6])@f([.28,.77,1])])
print('actual masses',W2,WB,W3,flush=True)
for file in sorted((P.parent/'cm04_2'/'data').glob('*.npz')):
 z=np.load(file);A,y=z['A'],z['y'];name=file.stem;W=WB if 'broad80' in name else W3 if name.startswith('q1') else W2;nonlin='nonlinear' in name or name.endswith('_300');add(name+'_true_cap',A,y,list(W*1.01),'nonlinear' if nonlin else 'compatible',None if nonlin else 0,True)
 if not nonlin:add(name+'_tight_cap',A,y,list(W*.8),'insufficient_cap',None,False)
print('TOTAL',len(out),'certified',sum(r['status']=='certified' for r in out),flush=True)
