import sys,itertools,json,heapq
from pathlib import Path
import numpy as np
from scipy.optimize import minimize,linprog
from fractions import Fraction as F
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'cm05'));from robust import certificate,obs,CAP,LOAD
from model import run
sys.path.insert(0,str(P.parent/'cm04_5'));from physical import solve
# Residual (m-z, z*m-z+2/5) with m,z in [0,1].
def toy_cell(a,b):
 v=[(m-z,z*m-z+F(2,5)) for z in (a,b) for m in (F(0),F(1))];B=np.array(v,float).T;n=4
 res=linprog([0]*n+[1],A_ub=np.r_[np.c_[B,-np.ones(2)],np.c_[-B,-np.ones(2)]],b_ub=np.zeros(4),A_eq=[[1]*n+[0]],b_eq=[1],bounds=(0,None),method='highs');assert res.success
 w=np.rint((res.ineqlin.marginals[2:]-res.ineqlin.marginals[:2])*10**10).astype(int);den=max(10**10,sum(abs(int(x)) for x in w));lo=max(F(0),min(sum(F(int(wi),den)*ri for wi,ri in zip(w,r)) for r in v));z=(a+b)/2;m=z-(z*z-z+F(2,5))/(1+z);m=max(F(0),min(F(1),m));up=max(abs(m-z),abs(z*m-z+F(2,5)));return lo,up
lo,u=toy_cell(F(0),F(1));initial=float(lo);heap=[(lo,F(0),F(1))];best=u;steps=0
while best-heap[0][0]>F(1,10**7):
 l,a,b=heapq.heappop(heap);c=(a+b)/2
 for x,y in [(a,c),(c,b)]:
  l,u=toy_cell(x,y);best=min(best,u);heapq.heappush(heap,(l,x,y))
 steps+=1
 if steps>10000:break
toy=dict(initial_lower=initial,lower=float(heap[0][0]),upper=float(best),exact=2*np.sqrt(2.4)-3,bisections=steps);print('toy',toy,flush=True)
(P/'uncertainty.json').write_text(json.dumps(dict(toy=toy,fe=[]),indent=2))
rng=np.random.default_rng(525);results=[]
for geom in ['hole','notch']:
 for gamma in [0,300]:
  U,Y,B,bd,free,p,_=run(8,geom,gamma,steps=len(LOAD)-1,load=LOAD);A=obs(U,B);y0=Y.ravel();nr=Y.shape[1];x,y=p.T;z=x if geom=='hole' else y;l=y if geom=='hole' else x
  delta=5e-4;E=np.zeros((2,*U.shape));
  for j in range(2):
   E[j,:,j::2]=np.sin(np.arange(len(LOAD))[:,None]*np.pi/(len(LOAD)-1))*np.sin(np.pi*z)[None,:]*np.cos((j+1)*np.pi*l)[None,:];E[j,:,bd]=0
  D=np.array([obs(e,B)*delta for e in E]);dy=np.zeros((2,len(y0)));dy[0,nr-1::nr]=delta*2*np.sin(np.arange(len(LOAD)-1));dy[1,nr-1::nr]=delta*2
  truth=rng.uniform(-.85,.85,2);An=A-np.einsum('j,jrc->rc',truth,D);yn=y0-truth@dy;noise=rng.uniform(-1e-7,1e-7,len(yn));noise.reshape(-1,nr)[:,:-1]=0;yn+=noise
  def at(z):return An+np.einsum('j,jrc->rc',z,D),yn+z@dy
  def vertices(bounds):return [at(np.array(s)) for s in itertools.product(*bounds)]
  def cert(bounds):
   a,b=zip(*vertices(bounds));return certificate(a,b,force=0.,grid=25)['lower']
  root=cert([[-1,1],[-1,1]])
  child=min(cert(bounds) for bounds in itertools.product([[-1,0],[0,1]],repeat=2)) if gamma else 0.;lower=max(root,child)
  def objective(z):
   a,b=at(z);m=np.linalg.lstsq(a,b,rcond=1e-10)[0];return np.linalg.norm(a@m-b)**2/delta**2
  fit=minimize(objective,[0,0],bounds=[(-1,1)]*2,method='Powell',options={'xtol':1e-9,'ftol':1e-10,'maxiter':100});est=np.round(fit.x,10);a,b=at(est);r=solve(a,b,CAP,tol=1e-7,amin=F(0),maxiter=100)
  row=dict(geometry=geom,gamma=gamma,delta=delta,root_lower=root,partition_lower=lower,upper=r['upper'],status=r['status'],estimated_z=est.tolist(),true_z=truth.tolist(),atoms=r['atoms'],mass_upper=r['physical_mass_upper'],z_error=float(np.max(abs(est-truth))))
  results.append(row);print(geom,gamma,root,lower,r['upper'],r['status'],flush=True);(P/'uncertainty.json').write_text(json.dumps(dict(toy=toy,fe=results),indent=2))
