"""Manufactured nonlinear antiplane hereditary mechanics benchmark.
Analytic monotonicity estimate using equilibrated manufactured flux and temporal interpolation defect.
Quadrature polynomial-exact in exact arithmetic, floating numerical checks only.
"""
import numpy as np,json
from pathlib import Path
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from numpy.polynomial.legendre import leggauss
P=Path(__file__).parent

def run(n,nt):
 gamma=20.;h=1/n;nd=(n+1)**2;nodes=np.array([(i*h,j*h) for j in range(n+1) for i in range(n+1)]);cells=np.array([[j*(n+1)+i,j*(n+1)+i+1,(j+1)*(n+1)+i,(j+1)*(n+1)+i+1] for j in range(n) for i in range(n)]);free=np.flatnonzero(np.all((nodes>0)&(nodes<1),axis=1));I=np.broadcast_to(cells[:,:,None],(len(cells),4,4)).ravel();J=np.broadcast_to(cells[:,None,:],(len(cells),4,4)).ravel();z,w=leggauss(7);z=(z+1)/2;w=w/2;B=[];W=[];grad=[]
 for y,wy in zip(z,w):
  for x,wx in zip(z,w):
   B.append(np.array([[-(1-y),1-y,-y,y],[-(1-x),-x,1-x,x]])/h);W.append(wx*wy*h*h);X=nodes[cells[:,0],0]+h*x;Y=nodes[cells[:,0],1]+h*y;grad.append(np.c_[(1-2*X)*Y*(1-Y),X*(1-X)*(1-2*Y)])
 B=np.array(B);W=np.array(W);grad=np.stack(grad,axis=1);phinorm=np.sqrt(np.einsum('g,egi,egi->',W,grad,grad));Kloc=np.einsum('g,gia,gib->ab',W,B,B);K=coo_matrix((np.tile(Kloc.ravel(),len(cells)),(I,J)),shape=(nd,nd)).tocsr()
 def scatter(flux):return np.bincount(cells.ravel(),weights=np.einsum('g,gia,egi->ea',W,B,flux).ravel(),minlength=nd)
 def nonlin(u):
  ep=np.einsum('gia,ea->egi',B,u[cells]);z=np.sum(ep*ep,axis=-1);flux=gamma*z[:,:,None]*ep;H=gamma*(z[:,:,None,None]*np.eye(2)+2*ep[:,:,:,None]*ep[:,:,None,:]);el=np.einsum('g,gia,egij,gjb->eab',W,B,H,B);return scatter(flux),coo_matrix((el.ravel(),(I,J)),shape=(nd,nd)).tocsr(),ep,flux
 rates=np.array([0.,.3,2.]);mass=np.array([1.,.5,1.]);dt=1/nt;q=np.exp(-rates*dt);g=np.ones(3);g[1:]=-np.expm1(-rates[1:]*dt)/(rates[1:]*dt);m=np.array([(mass*g)@q**k for k in range(nt)]);u=np.zeros(nd);oldgrad=np.zeros_like(grad);past=[];du=[];exact_errors=[];bound=[];flux_errors=[];time_def=[];eq=0
 for k in range(1,nt+1):
  t=k*dt;true=t*t*grad;c=mass[0]*t*t+sum(2*mass[i]*(t/rates[i]+np.expm1(-rates[i]*t)/rates[i]**2) for i in [1,2]);flux=c*grad+gamma*np.sum(true*true,axis=-1)[:,:,None]*true;rhs=scatter(flux);const=sum((m[j+1]*(K@du[-j-1]) for j in range(k-1)),np.zeros(nd))-m[0]*(K@u);prev=u.copy()
  for _ in range(20):
   f,H,ep,nl=nonlin(u);r=m[0]*(K@u)+const+f-rhs
   if max(abs(r[free]))<1e-12:break
   u[free]-=spsolve((m[0]*K+H)[free,:][:,free],r[free])
  else:raise RuntimeError('Newton')
  eq=max(eq,max(abs(r[free])));du.append(u-prev);past.append(ep-oldgrad);oldgrad=ep.copy();sh=sum(m[j]*past[-j-1] for j in range(k))+nl;err=np.sqrt(np.einsum('g,egi,egi->',W,ep-true,ep-true));rf=np.sqrt(np.einsum('g,egi,egi->',W,sh-flux,sh-flux));cpl=sum(m[j]*(((k-j)*dt)**2-((k-j-1)*dt)**2) for j in range(k));td=abs(cpl-c)*phinorm;est=(rf+td+sum((m[k-i-1]-m[k-i])*bound[i-1] for i in range(1,k)))/m[0];assert err<=est+1e-12;exact_errors.append(float(err));bound.append(float(est));flux_errors.append(float(rf));time_def.append(float(td))
 return dict(n=n,nt=nt,dofs=nd,max_H1_error=max(exact_errors),max_bound=max(bound),uniform_bound=max(np.array(flux_errors)+time_def)/m[-1],max_flux_error=max(flux_errors),max_temporal_defect=max(time_def),equilibrium=float(eq),checks=nt)
if __name__=='__main__':
 out=[]
 for n,nt in [(4,8),(8,8),(16,8),(24,8),(16,4),(16,16),(16,32)]:
  a=run(n,nt);out.append(a);print(a,flush=True)
 (P/'manufactured.json').write_text(json.dumps(out,indent=2))
