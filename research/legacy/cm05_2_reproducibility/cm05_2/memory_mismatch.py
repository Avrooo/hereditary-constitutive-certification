"""Test measured differential prehistory; initial states at start of record shared, not assumed zero in derivation."""
import sys,json,itertools
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'cm05'));from model import run
from robust import obs,certificate,CAP
rng=np.random.default_rng(5821)
post=np.array([0,.0125,.025,.025,.0125,0,-.0125,0,.025]); force_tol=1e-5;out=[]
for geom,amp,gamma in itertools.product(['hole','notch'],[.025,.05],[0,300]):
 pre=np.array([0,amp,amp,-amp,0.]);p=len(pre)-1
 U=[];Y=[]
 for i in range(3):
  prep=pre.copy();prep[1]*=1+.01*(i==1)+.02*(i==2);prep[2]*=1-.015*(i==2)
  load=np.r_[prep,i*post[1:]];u,y,B,bd,free,*_=run(8,geom,gamma,steps=len(load)-1,load=load);U.append(u);Y.append(y)
 for delta in [1e-6,1e-5]:
  # Measurements with independently bounded errors; inverse receives these only.
  Um=np.array(U);Um[:,:,free]+=rng.uniform(-delta,delta,(3,Um.shape[1],len(free)));Ym=np.array(Y);Ym[:,:, -1]+=rng.uniform(-force_tol,force_tol,(3,Ym.shape[1]));c=np.array([1,-2,1])/4
  uc=np.einsum('i,ikn->kn',c,Um);yc=np.einsum('i,ikr->kr',c,Ym)[p:].ravel();A=obs(uc,B,pre=p)
  # Boundary controls exact; normalized combination error <= delta.
  budget=2*delta*np.einsum('j,jr->r',CAP,np.sum(abs(B[:,:,free]),axis=2));budget[-1]+=force_tol;budget=np.tile(budget,len(post)-1)
  cert=certificate([A],[yc],force=budget);naive=max(0.,float(np.max(abs(yc.reshape(-1,B.shape[1])[:,-1]))-force_tol))
  row=dict(geometry=geom,amplitude=amp,gamma=gamma,delta=delta,lower=cert['lower'],naive=naive,noise_budget_max=float(max(budget)),w=cert['w'],den=cert['den']);out.append(row);print(row['geometry'],amp,gamma,delta,naive,cert['lower'],flush=True)
  (P/'memory_mismatch.json').write_text(json.dumps(out,indent=2))
