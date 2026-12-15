"""Replicated unknown prehistory, and equal-budget model-discrimination pilot."""
import sys,json,itertools
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'cm05'));from model import run
from robust import Q,W
rng=np.random.default_rng(5072);memory=[]
# All branches share the same unknown initial history for the exact-cancellation case.
# The solver receives only the reaction observations after the preparation phase.
post=np.array([0,.0125,.025,.025,.0125,0,-.0125,0,.025]);tol=1e-5
for geom,amp,gamma in itertools.product(['hole','notch'],[.025,.05],[0,300]):
 pre=np.array([0,amp,amp,-amp,0.]);p=len(pre)-1
 # F_a, F_2a, F_0 with exactly identical prehistory. Add bounded independent measurement error.
 def measurement(scale,prep):
  L=np.r_[prep,scale*post[1:]]
  return run(8,geom,gamma,steps=len(L)-1,load=L)[1][p:,-1]
 F0,F1,F2=[measurement(i,pre) for i in [0,1,2]]
 noisy=np.array([F0,F1,F2])+rng.uniform(-tol,tol,(3,len(F0)))
 naive=max(0,np.max(abs(noisy[2]-2*noisy[1]))/3-tol)
 cancel=max(0,np.max(abs(noisy[2]-2*noisy[1]+noisy[0]))/4-tol)
 # Independent preconditioning mismatch stress test; do not treat as guaranteed matching.
 mismatch=pre.copy();mismatch[1]*=1.02;F2b=measurement(2,mismatch)
 bad=max(0,np.max(abs(F2b-2*F1+F0))/4-tol)
 memory.append(dict(geometry=geom,amplitude=amp,gamma=gamma,naive=float(naive),cancel=float(cancel),mismatch_score=float(bad),exact_defect=float(np.max(abs(F2-2*F1+F0)))))
 print('memory',memory[-1],flush=True)
(P/'memory.json').write_text(json.dumps(memory,indent=2))
# 1-D strain-controlled thermodynamically dissipative model: x=epsilon-alpha,
# alpha_dot=lambda*x*(1+beta*x^2), elastic energy .5 E x^2 + .5 E_inf eps^2 + gamma eps^4/4.
# Stress-dependent mobility (beta>=0) causes nonlinear relaxation, not just nonlinear elasticity.
# Equal duration, max amplitude, increment and total variation bound, two common sample times.
# All paths reach 1; control points are on 1/4 lattice, start 0 and end anywhere.
# Scaled nondimensional strains; use exact linear updates for FIM and RK4 for nonlinear ODE.
T=12;MAXVAR=12;paths=[]
for ds in itertools.product([-1,0,1],repeat=T):
 if sum(abs(x) for x in ds)>MAXVAR:continue
 v=np.r_[0,np.cumsum(ds)]
 if v.max()!=4 or v.min()<0 or v.max()>4:continue
 paths.append(v/4)
paths=np.array(paths);print('feasible paths',len(paths),flush=True)
# Choose reproducible subset 320 random plus conventional paths, all obey identical constraints.
standard={'ramp_hold':[0,1,2,3,4,4,4,4,4,4,4,4,4], 'ramp_unload':[0,1,2,3,4,3,2,1,0,0,0,0,0], 'two_pulse':[0,1,2,3,4,3,2,1,0,1,2,3,4], 'late_ramp':[0,0,0,0,0,0,0,0,0,1,2,3,4], 'ramp_hold_unload':[0,1,2,3,4,4,4,4,4,3,2,1,0]}
C=np.r_[np.array(list(standard.values()))/4,paths[rng.choice(len(paths),320,replace=False)]];names=list(standard)+[f'random_{i}' for i in range(320)];pairs=np.array(list(itertools.combinations(range(T),2)))
def forward(Ps,lam=.4,E=1.,Ei=.6,beta=0.,gamma=0.,sub=32):
 # vectorized both amplitude levels
 ps=np.stack([Ps/2,Ps],axis=1);x=np.zeros(ps.shape[:2]);F=[];dt=1/sub
 for k in range(T):
  d=ps[:,:,k+1]-ps[:,:,k]
  if beta==0:x=np.exp(-lam)*x+(1-np.exp(-lam))/lam*d
  else:
   def f(z):return d-lam*z*(1+beta*z*z)
   for j in range(sub):
    a=f(x);b=f(x+.5*dt*a);c=f(x+.5*dt*b);d4=f(x+dt*c);x+=dt*(a+2*b+2*c+d4)/6
  e=ps[:,:,k+1];F.append(E*x+Ei*e+gamma*e**3)
 return np.stack(F,axis=-1)
# Four training alternatives: elastic stiffening and relaxation kinetics, two rates each.
train=[dict(lam=.2,gamma=.12),dict(lam=.8,gamma=.12),dict(lam=.2,beta=3),dict(lam=.8,beta=3)]
noise=.0005
F=np.array([forward(C,**a) for a in train]);dev=F[:,:,1,:]-2*F[:,:,0,:];L=np.maximum(0,abs(dev)/3-noise)
# Robust certificate design: min across training scenarios of max over two observations.
cert_scores=np.min(np.max(L[:,:,pairs],axis=-1),axis=0)
# T-like design: squared residual after fitting unrestricted force at each time (only amplitude proportionality).
# Pair difference normalized by sqrt(5), common scale; objective maximin across same training alternatives.
t_scores=np.min(np.sum(dev[:,:,pairs]**2/5,axis=-1),axis=0)
# D-optimal proxy with known nominal relaxation rate, two unknown moduli, same two times.
f1=forward(C,lam=.4,E=1,Ei=0)[:,1];f2=forward(C,lam=.4,E=0,Ei=1)[:,1];d_scores=(f1[:,pairs[:,0]]*f2[:,pairs[:,1]]-f1[:,pairs[:,1]]*f2[:,pairs[:,0]])**2
# Each conventional path independently selects best certificate sampling times on training data.
choices={}
for label,s in [('certificate',cert_scores),('T_like',t_scores),('D_optimal',d_scores)]:
 i,j=np.unravel_index(np.argmax(s),s.shape);choices[label]=(int(i),int(j))
for i,name in enumerate(standard):choices[name]=(i,int(np.argmax(cert_scores[i])))
# held-out alternatives not used in selection
held=[]
for family in ['linear','elastic','kinetic','mixed']:
 for k in range(30):
  a=dict(lam=float(rng.uniform(.12,1.1)),E=float(rng.uniform(.7,1.4)),Ei=float(rng.uniform(.35,.85)),gamma=0.,beta=0.)
  if family in ['elastic','mixed']:a['gamma']=float(rng.uniform(.025,.25))
  if family in ['kinetic','mixed']:a['beta']=float(rng.uniform(.7,5.5))
  f=forward(C,**a);# independent bounded force noise
  f+=rng.uniform(-noise,noise,f.shape)
  score=np.maximum(0,abs(f[:,1]-2*f[:,0])/3-noise)
  r={label:float(np.max(score[i,pairs[j]])) for label,(i,j) in choices.items()}
  # Random designs choose their two sample times based on same training objective.
  ir=np.arange(5,len(C));jr=np.argmax(cert_scores[ir],axis=1);r['random_median']=float(np.median(np.max(score[ir[:,None],pairs[jr]],axis=1)))
  held.append(dict(family=family,params=a,scores=r))
summary={}
for family in ['linear','elastic','kinetic','mixed']:
 subset=[x['scores'] for x in held if x['family']==family];summary[family]={label:dict(median=float(np.median([s[label] for s in subset])),rejected=sum(s[label]>1e-12 for s in subset)) for label in subset[0]}
choice_out={label:dict(name=names[i],path=C[i].tolist(),times=(pairs[j]+1).tolist(),training_cert=float(cert_scores[i,j])) for label,(i,j) in choices.items()}
print('choices',choice_out,'summary',summary,flush=True);(P/'design.json').write_text(json.dumps(dict(feasible_paths=len(paths),candidate_count=len(C),choices=choice_out,summary=summary,held=held),indent=2))
# Integrator refinement on selected path for all held out parameters.
i,j=choices['certificate'];err=max(float(np.max(abs(forward(C[i:i+1],**a['params'],sub=32)-forward(C[i:i+1],**a['params'],sub=128)))) for a in held)
print('max time integration difference',err,flush=True)
