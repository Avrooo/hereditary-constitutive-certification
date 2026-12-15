"""Fixed smooth virtual-work probes and mesh-independent gradient normalization."""
import sys,json,numpy as np
from pathlib import Path
from numpy.polynomial.legendre import leggauss
P=Path(__file__).parent
sys.path.insert(0,str(P.parent/'cm04_core'));from q1 import run,setup
from production import solve

def probes(n,geom):
 p,e,ix,B,wt,bd,move,free=setup(n,geom);x,y=p.T
 # Three analytic functions per component, zero on outer Dirichlet edges; plus affine lifting for reaction.
 # polynomials are specified by explicit functions and derivatives
 def functions(x,y):
  f=x*(1-x)*y*(1-y);fx=(1-2*x)*y*(1-y);fy=x*(1-x)*(1-2*y)
  return [(f,fx,fy),(f*(2*x-1),fx*(2*x-1)+2*f,fy*(2*x-1)),(f*(2*y-1),fx*(2*y-1),fy*(2*y-1)+2*f)]
 # Exact integral (polynomial degrees <= 8) of gradient norms over fixed physical domain using 6-point Gauss.
 z,w=leggauss(6);xx,yy=np.meshgrid(z,z,indexing='xy');ww=np.outer(w,w);pn=p[e];lo=pn.min(axis=1);hi=pn.max(axis=1);X=lo[:,0,None,None]+(xx+1)*(hi-lo)[:,0,None,None]/2;Y=lo[:,1,None,None]+(yy+1)*(hi-lo)[:,1,None,None]/2;W=ww*(hi-lo)[:,0,None,None]*(hi-lo)[:,1,None,None]/4
 norms=[np.sqrt(np.sum(W*(dx**2+dy**2))) for _,dx,dy in functions(X,Y)]
 rows=[]
 for (v,_,_),norm in zip(functions(x,y),norms):
  for i in [0,1]:
   z=np.zeros(2*len(p));z[i::2]=v/norm;rows.append(np.r_[z[free],0.])
 z=np.zeros(2*len(p));z[::2]=(x if geom=='hole' else y)/np.sqrt(np.sum(W));rows.append(np.r_[z[free],1/np.sqrt(np.sum(W))]);return np.array(rows)

out=[]
for geom in ['hole','notch']:
 for n in [8,16,32]:
  V=probes(n,geom)
  for gamma in [0,300]:
   A,y,info=run(n,geom,gamma,steps=16);nr=A.shape[0]//16;AA=np.vstack([V@a for a in A.reshape(16,nr,-1)]);yy=np.concatenate([V@v for v in y.reshape(16,nr)]);r=solve(AA,yy,M=(5,5,5),tol=1e-7,maxiter=100);out.append(dict(info,probes=len(V),result=r));print(geom,n,gamma,r['lower'],r['upper'],r['status'],flush=True)
(P/'probes.json').write_text(json.dumps(out,indent=2))
