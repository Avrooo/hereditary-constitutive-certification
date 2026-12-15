"""Synthetic affine coupled uncertainty, optimistic (existential) compatibility.
Rational vertex lower certificates on the rounded affine data, conservative lattice allowance.
"""
from pathlib import Path
import sys,json,time,itertools,numpy as np
from fractions import Fraction as F
P=Path(__file__).parent;sys.path.insert(0,str(P.parent/'v3_stage3'))
from solver_progress import solve,S,support,f_bounds,upper
from fe3d import setup,observation,W
caps=[F(str(x)) for x in W];EPS=F(1,100000);N=F(1,1000000)
def exact_data(A,y):return np.rint(A*S).astype(np.int64),np.rint(y*S).astype(np.int64)
def dual_lower(ai,yi,d,T):
 if d is None:return F(0)
 ix=d['indices'];ww=d['w'];den=d['den'];assert sum(map(abs,ww))<=den
 p=[F(sum(int(v)*int(a) for v,a in zip(ww,ai[ix,k]) if v),S*den) for k in range(ai.shape[1])];wy=F(sum(int(v)*int(a) for v,a in zip(ww,yi[ix]) if v),S*den)
 su=sum(caps[j]*support(p[j*T:(j+1)*T],F(1,10**9)/sum(caps),[F(i,8) for i in range(9)],F(0),limit=1200)[0] for j in range(4));return wy-su

def perturb(z,n,drive):
 A,y,U,p=z['A'],z['y'],z['U'],z['p'];T=len(U)-1
 # z1 shared 2% common calibration; z2 a smooth shape distortion plus 1% force gain.
 # Both are illustrative imposed uncertainty directions, not measured instrument statistics.
 shape=np.sin(np.pi*p[:,0])*np.sin(np.pi*p[:,1])*np.sin(np.pi*p[:,2]);delta=np.zeros_like(U);delta[:,drive::3]=.01*z['load'][:,None]*shape[None,:];delta[:,(drive+1)%3::3]=.005*z['load'][:,None]*shape[None,:]
 B,_=observation(delta,setup(n,drive));return [(0.02*A,0.02*y),(B,.01*y)]
def witness_upper(ai,yi,r,T):
 at=[[(F(q),F(v)) for q,v in x] for x in r['atoms']];assert all(sum(v*f_bounds(q)[1] for q,v in a)<=c for a,c in zip(at,caps));m=[sum((v*q**k for q,v in a),F(0)) for a in at for k in range(T)];return upper(ai,yi,m)[0]

def state(l,u):return 'incompatible' if l>EPS else 'compatible' if u<=EPS else 'unresolved'
out=[];nominal_records=[]
# Use coarse 3D cases for uncertainty sweep; repeat both nonlinear fine cases as available.
for name in ['hex_4_0_0','hex_4_1_0','hex_4_0_1200','hex_4_1_1200','hex_8_0_1200','hex_8_1_1200']:
 for _ in range(120):
  try:
   r=next(x for x in json.loads((P/'hex_results.json').read_text()) if x['name']==name);break
  except (StopIteration,FileNotFoundError,json.JSONDecodeError):time.sleep(1)
 else:raise RuntimeError(name)
 z=np.load(P/(name+'.npz'));A,y=z['A'],z['y'];T=r['steps'];rr=r['result'];directions=perturb(z,r['n'],r['drive']);b=F(1,S)*(1+T*sum(caps));aa,yy=exact_data(A,y)
 # Center biased by known synthetic nuisance z=(0.8,-0.6) so the clean dataset is recovered at (-0.8,+0.6).
 # Here the two clean-compatible cases test whether the uncertainty-aware rule avoids false rejection.
 center=(.8,-.6) if r['gamma']==0 else (0.,0.);Ac=A+sum(v*d[0] for v,d in zip(center,directions));yc=y+sum(v*d[1] for v,d in zip(center,directions));nom=solve(Ac,yc,W,tol=5e-7,time_limit=8,maxiter=120,seed=[[q for q,v in a] for a in rr['atoms']]) if r['gamma']==0 else rr
 # Use both nominal and clean witnesses as candidates; only consider realizations inside the box.
 bank=[d for d in [nom['dual'],rr['dual']] if d is not None];nominal_records.append(dict(name=name,center=center,nominal=nom));(P/'uncertainty_nominal_certificates.json').write_text(json.dumps(nominal_records,indent=2));ai0,yi0=exact_data(Ac,yc);l0=max([F(0)]+[dual_lower(ai0,yi0,d,T)-b for d in bank]);u0=witness_upper(ai0,yi0,nom,T)+b
 for rho in [0,.25,.5,.8,1,2,4,8]:
  rad=F(str(rho));corners=list(itertools.product([-rho,rho],repeat=2)) if rho else [(0.,0.)];vertices=[exact_data(Ac+sum(v*d[0] for v,d in zip(c,directions)),yc+sum(v*d[1] for v,d in zip(c,directions))) for c in corners]
  # Independent componentwise allowance (actual rounded perturbation maxima, with extra lattice allowance).
  amax=np.maximum.reduce([abs(av-ai0) for av,yv in vertices]);ymax=np.maximum.reduce([abs(yv-yi0) for av,yv in vertices]);dv=np.array([float(c) for c in caps for _ in range(T)]);# safe rational row max, upper caps by integer ceilings
  den=10**8;cw=np.array([int(np.ceil(float(c)*den))+1 for c in caps for _ in range(T)],dtype=object)
  penalty=F(max(int(x) for x in (amax.astype(object)@cw+ymax.astype(object)*den)),S*den)+2*b
  independent=max(F(0),l0-penalty-N)
  vertex_bounds=[[dual_lower(av,yv,d,T) for av,yv in vertices] for d in bank];coupled=max([F(0)]+[min(v)-b-N for v in vertex_bounds])
  # Feasible candidates at center and at clean point if included; every candidate is rationally verified.
  u=max(F(0),u0-N)
  if rho>=max(map(abs,center)):
   u=min(u,max(F(0),witness_upper(aa,yy,rr,T)+b-N))
  # Vertex upper candidates: use nominal witness, no optimizing data realization beyond finite list.
  for av,yv in vertices:u=min(u,max(F(0),witness_upper(av,yv,nom,T)+b-N))
  assert coupled<=u and independent<=u
  out.append(dict(name=name,rho=rho,center_bias=center,independent_lower=float(independent),coupled_lower=float(coupled),upper=float(u),independent_decision=state(independent,u),coupled_decision=state(coupled,u),nominal_lower=float(l0),nominal_upper=float(u0),independent_penalty=float(penalty),additive_allowance=float(N),tolerance=float(EPS),nominal_status=nom['status'],coupled_lower_exact=str(coupled),independent_lower_exact=str(independent),upper_exact=str(u),vertex_bounds_exact=[[str(v) for v in bds] for bds in vertex_bounds]))
  print(name,rho,state(coupled,u),float(independent),float(coupled),float(u),flush=True)
  (P/'uncertainty_results.json').write_text(json.dumps(out,indent=2))
