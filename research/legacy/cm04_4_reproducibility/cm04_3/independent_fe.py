"""Independent tensor-product exact Q1 assembly, plus manufactured scalar shear PDE.
No third-party FE library. Exact integration of bilinear basis on aligned rectangles."""
import numpy as np,json,sys
from pathlib import Path
from scipy.sparse import coo_matrix,diags,kron
from scipy.sparse.linalg import splu,spsolve
from numpy.polynomial.legendre import leggauss
P=Path(__file__).parent

def matrices(n,geom):
 nodes=np.array([(i/n,j/n) for j in range(n+1) for i in range(n+1)]);cells=[]
 for j in range(n):
  for i in range(n):
   x=(i+.5)/n;y=(j+.5)/n
   if geom=='hole' and abs(x-.5)<.25 and abs(y-.5)<.25:continue
   if geom=='notch' and (x<.25 or x>.75) and abs(y-.5)<.25:continue
   a=j*(n+1)+i;cells.append([a,a+1,a+n+1,a+n+2]) # tensor order, unlike q1.py
 cells=np.array(cells);used,inv=np.unique(cells,return_inverse=True);cells=inv.reshape(-1,4);p=nodes[used];h=1/n
 # exact 1D mass, stiffness, and derivative-value integrals
 m=h*np.array([[2,1],[1,2]])/6;k=np.array([[1,-1],[-1,1]])/h;c=np.array([[-1,-1],[1,1]])/2
 grad=[[np.kron(m,k),np.kron(c.T,c)],[np.kron(c,c.T),np.kron(k,m)]]
 # strain = Bx ux + By uy in engineering shear notation
 maps=[[(0,0),(2,1)],[(1,1),(2,0)]]
 a=np.array([.75,.25,np.sqrt(3)/4]);Ds=[np.array([[4/3,-2/3,0],[-2/3,4/3,0],[0,0,1.]]),np.array([[1.,1,0],[1,1,0],[0,0,0]]),np.outer(a,a)]
 ix=(2*cells[:,:,None]+np.arange(2)).reshape(-1,8);nd=2*len(p);I=np.broadcast_to(ix[:,:,None],(len(ix),8,8)).ravel();J=np.broadcast_to(ix[:,None,:],(len(ix),8,8)).ravel();Ks=[]
 for D in Ds:
  E=np.zeros((8,8))
  for u in range(2):
   for v in range(2):
    for i,k1 in maps[u]:
     for j,k2 in maps[v]:E[u::2,v::2]+=D[i,j]*grad[k1][k2]
  Ks.append(coo_matrix((np.tile(E.ravel(),len(ix)),(I,J)),shape=(nd,nd)).tocsr())
 axis=0 if geom=='hole' else 1;f=np.flatnonzero(p[:,axis]==0);move=2*np.flatnonzero(p[:,axis]==1);bd=np.r_[2*f,2*f+1,move,move+1];free=np.setdiff1d(np.arange(nd),bd)
 return Ks,nd,move,bd,free

def reproduce(n,geom,steps=16):
 Ks,nd,move,bd,free=matrices(n,geom);q=[[.19,.64,1],[.36,.88,1],[.28,.77,1]];w=[[.65,.45,.8],[.7,.4,1.2],[.5,.3,.6]]
 mom=np.array([[sum(a*b**k for a,b in zip(ww,qq)) for k in range(steps)] for ww,qq in zip(w,q)]);K=sum(m[0]*k for m,k in zip(mom,Ks));fac=splu(K[free,:][:,free].tocsc());U=[np.zeros(nd)];du=[];ys=[];gs=[[] for _ in Ks];load=np.interp(np.arange(steps+1)/steps,np.arange(9)/8,[0,.02,.045,.045,.015,-.025,-.025,.035,.05]);eq=0
 def obs(r):return np.r_[r[free],r[move].sum()]
 for t,L in enumerate(load[1:]):
  prev=sum((mom[j,k+1]*Ks[j]@du[-k-1] for j in range(3) for k in range(t)),np.zeros(nd));u=np.zeros(nd);u[move]=L;rhs=K@U[-1]-prev-K@u;u[free]=fac.solve(rhs[free]);d=u-U[-1];du.append(d);U.append(u);r=K@d+prev;ys.append(obs(r));eq=max(eq,max(abs(r[free])))
  for j,k in enumerate(Ks):gs[j].append(obs(k@d))
 nr=len(free)+1;A=np.zeros((steps*nr,3*steps))
 for t in range(steps):
  for j in range(3):A[t*nr:(t+1)*nr,j*steps:j*steps+t+1]=np.array(gs[j])[t::-1].T
 return A,np.concatenate(ys),eq

def manufactured(n,nt):
 # antiplane shear with homogeneous Dirichlet on unit square. Exact u=t^2*sin(pi*x)*sin(pi*y).
 # physical relaxation G(t)=1+exp(-2t)+0.5exp(-0.3t), not fixed transformed q across temporal refinements.
 h=1/n;K1=diags([-np.ones(n-2),2*np.ones(n-1),-np.ones(n-2)],[-1,0,1])/h;M1=diags([np.ones(n-2),4*np.ones(n-1),np.ones(n-2)],[-1,0,1])*h/6;K=(kron(K1,M1)+kron(M1,K1)).tocsc();fac=splu(K);x=np.arange(1,n)/n;sin=np.sin(np.pi*x);phi=np.kron(sin,sin);# exact nodal hat-integral of sin(pi*x)
 f1=2*(1-np.cos(np.pi*h))/(h*np.pi**2)*sin;f=2*np.pi**2*np.kron(f1,f1)
 # coefficient for exact convolution of derivative 2t against exp(-lambda*t)
 l=np.array([0.,2.,.3]);w=np.array([1.,1.,.5]);dt=1/nt;q=np.exp(-l*dt);g=np.ones(3);g[1:]=-np.expm1(-l[1:]*dt)/(l[1:]*dt);m=w*g;z=np.zeros((3,len(phi)));u=np.zeros(len(phi));v0=u.copy()
 for t in np.arange(1,nt+1)*dt:
  exact=np.r_[t*t,2*(t/l[1:]+np.expm1(-l[1:]*t)/l[1:]**2)];rhs=f*(w@exact)-K@((m*q)@z-m.sum()*u);v=fac.solve(rhs/m.sum());z=q[:,None]*z+(v-u);u=v
 # nodal RMS approximates spatial L2, energy dual norm of interpolated exact solution residual
 exact=phi;err=u-exact;energy=np.sqrt(err@(K@err));r=K@err;dual=np.sqrt(r@fac.solve(r));cont=np.sqrt(max(0,u@(K@u)-2*u@f+np.pi**2/2));semi=fac.solve(f);te=u-semi;return dict(continuum_H1=float(cont),temporal_H1=float(np.sqrt(te@(K@te))),n=n,nt=nt,dofs=len(phi),nodal_rms=float(np.sqrt(np.mean(err**2))),energy_error=float(energy),dual_norm=float(dual),weak_probe=float(abs(phi@r)/np.sqrt(phi@(K@phi))))
if __name__=='__main__':
 out=[]
 for geom in ['hole','notch']:
  f=P.parent/'cm04_core'/f'q1_{geom}_0.npz';z=np.load(f);A,y,e=reproduce(12,geom);a=dict(geometry=geom,A_error=float(np.max(abs(A-z['A']))),y_error=float(np.max(abs(y-z['y']))),equilibrium=e);out.append(a);print(a)
 studies=[manufactured(n,256) for n in [8,16,32,64]]+[manufactured(64,nt) for nt in [4,8,16,32,64,128]]
 for a in studies:print(a)
 (P/'fe.json').write_text(json.dumps(dict(reproduction=out,manufactured=studies),indent=2))
