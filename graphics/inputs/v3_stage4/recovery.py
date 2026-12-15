"""Blind nuisance grid screening: no clean witness or true nuisance used as a seed.
Uses fixed-grid LP on selected rows to propose a nuisance; certifies full rows after refinement."""
from pathlib import Path
import sys,json,numpy as np
from scipy.optimize import linprog
from fractions import Fraction as F
P=Path(__file__).parent;sys.path.insert(0,str(P.parent/'v3_stage3'))
from solver_progress import solve
from fe3d import W,setup,observation
out=[]
for drive in [0,1]:
 name=f'hex_4_{drive}_0';z=np.load(P/(name+'.npz'));A,y,U,p=z['A'],z['y'],z['U'],z['p'];T=len(U)-1;nr=len(z['free'])+1
 shape=np.sin(np.pi*p[:,0])*np.sin(np.pi*p[:,1])*np.sin(np.pi*p[:,2]);delta=np.zeros_like(U);delta[:,drive::3]=.01*z['load'][:,None]*shape[None,:];delta[:,(drive+1)%3::3]=.005*z['load'][:,None]*shape[None,:];B,_=observation(delta,setup(4,drive));C=.01*y
 # construct blinded observed inputs; the search below receives only center and uncertainty directions
 Ac=1.016*A-.6*B;yc=1.016*y-.6*C
 # shared common scaling direction not searched in this restricted candidate generator; z1=0 is admissible.
 ix=np.union1d(np.argsort(np.linalg.norm(Ac,axis=1)+abs(yc))[-220:],np.arange(nr-1,len(y),nr));q=np.linspace(.01,1,41);V=q[None,:]**np.arange(T)[:,None];f=np.array([-np.log(x)/(1-x) if x<1 else 1 for x in q]);mass=np.zeros((4,4*len(q)+1))
 for j in range(4):mass[j,j*len(q):(j+1)*len(q)]=f
 scores=[]
 for k in range(-4,5):
  v=k/5;Av=Ac+v*B;yv=yc+v*C;H=np.hstack([Av[:,j*T:(j+1)*T]@V for j in range(4)]);h=H[ix];m=len(ix);lp=linprog(np.r_[np.zeros(H.shape[1]),1],A_ub=np.vstack([np.c_[h,-np.ones(m)],np.c_[-h,-np.ones(m)],mass]),b_ub=np.r_[yv[ix],-yv[ix],W],bounds=(0,None),method='highs')
  if lp.success:scores.append((float(np.max(abs(yv-H@lp.x[:-1]))),v))
 scores.sort();v=scores[0][1];r=solve(Ac+v*B,yc+v*C,W,tol=1e-6,time_limit=14,maxiter=140);out.append(dict(name=name,rho=.8,nuisance=[0,v],proposals=scores,result=r,decision='compatible' if r['upper']<=1e-5 else 'unresolved'));(P/'recovery_results.json').write_text(json.dumps(out,indent=2));print(name,v,r['status'],r['upper'],flush=True)
