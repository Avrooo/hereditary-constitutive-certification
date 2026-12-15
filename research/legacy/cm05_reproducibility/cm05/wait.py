import numpy as np,json
from pathlib import Path
from robust import run,obs,certificate,CAP,LOAD,Q,W,g
P=Path(__file__).parent
# finite prior excursion from zero to zero: all-rate bound D(1-exp(-lambda P))*exp(-lambda t).
def envelope(P,t):
 if t==0:return 1.
 return P/(P+t)*np.exp(-t/P*np.log1p(P/t))
out=[];checks=[];rng=np.random.default_rng(42)
for j in range(1000):
 N=int(rng.integers(2,16));wait=float(rng.uniform(0,30));q=float(np.exp(-10**rng.uniform(-4,2)));u=np.r_[0,rng.uniform(-1,1,N-1),0];z=0.
 for du in np.diff(u):z=q*z+g(q)*du
 actual=abs(z)*q**wait;bound=max(abs(u))*envelope(N,wait);checks.append(actual<=bound+1e-14)
for geom in ['hole','notch']:
 for gamma in [0,300]:
  for wait in [0,4,16]:
   # Physical boundary excursion followed by rest; interior displacements can continue relaxing.
   load=np.r_[0,.025,.05,.025,0,np.zeros(wait),LOAD[1:]];pre=4+wait;U,Y,B,*_=run(8,geom,gamma,steps=len(load)-1,load=load);A=obs(U[pre:],B);y=Y[pre:].ravel();r=certificate([A],[y]);w=np.array(r['w'],float)/r['den'];nr=Y.shape[1]
   # General prehistory may not return every interior DOF to zero. Integration by parts includes start offset.
   # Given |u(s)|<=D over finite excursion, no assumption on wait relaxation fields except known bound.
   # For known full-field return to zero before waiting, special sharper bound applies. Here use finite total prehistory
   # and measured initial displacement term, without claiming full-field return.
   D=1.05*np.max(abs(U[:pre+1]),axis=0);uinit=U[pre];bud=[]
   for k in range(1,len(U)-pre):
    # integral of q^s *du over prior duration: uinit - lambda integral exp(...) u(s) ds, times exp(-lambda*k)
    # use |uinit| + D*max(exp(-lambda*k)*(1-exp(-lambda*pre)))
    b=sum(CAP[j]*(abs(B[j])@(abs(uinit)+D*envelope(pre,k))) for j in range(3));bud.extend(b)
   penalty=float(abs(w)@bud);L=max(0,r['lower']-penalty-1e-10);out.append(dict(geom=geom,gamma=gamma,wait=wait,nominal=r['lower'],memory_bound=penalty,lower=L,initial_norm=float(max(abs(uinit)))));print(geom,gamma,wait,r['lower'],L,flush=True)
(P/'wait.json').write_text(json.dumps(dict(scalar_checks=int(sum(checks)),cases=out),indent=2))
