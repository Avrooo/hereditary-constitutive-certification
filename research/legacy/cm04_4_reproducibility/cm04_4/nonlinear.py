"""Independent tensor-product nonlinear Q1 assembly and direct hereditary convolution."""
import sys,time,json,numpy as np
from pathlib import Path
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from numpy.polynomial.legendre import leggauss
P=Path(__file__).parent
sys.path.insert(0,str(P.parent/'cm04_3'));from independent_fe import matrices

def run(n,geom,steps=16,order=2):
 K,nd,move,bd,free=matrices(n,geom);p=np.array([(i/n,j/n) for j in range(n+1) for i in range(n+1)]);e=[]
 for j in range(n):
  for i in range(n):
   x=(i+.5)/n;y=(j+.5)/n
   if geom=='hole' and abs(x-.5)<.25 and abs(y-.5)<.25:continue
   if geom=='notch' and (x<.25 or x>.75) and abs(y-.5)<.25:continue
   a=j*(n+1)+i;e.append([a,a+1,a+n+1,a+n+2])
 used,iv=np.unique(e,return_inverse=True);e=iv.reshape(-1,4);ix=(2*e[:,:,None]+np.arange(2)).reshape(-1,8);I=np.broadcast_to(ix[:,:,None],(len(e),8,8)).ravel();J=np.broadcast_to(ix[:,None,:],(len(e),8,8)).ravel();z,w=leggauss(order);z=(z+1)/2;w=w/2
 B=[];W=[]
 for y,wy in zip(z,w):
  for x,wx in zip(z,w):
   dx=n*np.array([-(1-y),1-y,-y,y]);dy=n*np.array([-(1-x),-x,1-x,x]);b=np.zeros((3,8));b[0,::2]=dx;b[1,1::2]=dy;b[2,::2]=dy;b[2,1::2]=dx;B.append(b);W.append(wx*wy/n**2)
 B=np.array(B);W=np.array(W);D=np.diag([1,1,.5]);gamma=300
 def nonlin(u):
  ep=np.einsum('gia,ea->egi',B,u[ix]);s=ep@D;v=np.sum(ep*s,axis=-1);f=gamma*np.einsum('g,gia,eg,egi->ea',W,B,v,s);H=gamma*(v[:,:,None,None]*D+2*s[:,:,:,None]*s[:,:,None,:]);ke=np.einsum('g,gia,egij,gjb->eab',W,B,H,B);return np.bincount(ix.ravel(),weights=f.ravel(),minlength=nd),coo_matrix((ke.ravel(),(I,J)),shape=(nd,nd)).tocsr()
 qs=[[.19,.64,1],[.36,.88,1],[.28,.77,1]];ws=[[.65,.45,.8],[.7,.4,1.2],[.5,.3,.6]];m=np.array([[sum(a*b**k for a,b in zip(w,q)) for k in range(steps)] for w,q in zip(ws,qs)]);C=sum(m[j,0]*K[j] for j in range(3));load=np.interp(np.arange(steps+1)/steps,np.arange(9)/8,[0,.02,.045,.045,.015,-.025,-.025,.035,.05]);u=np.zeros(nd);du=[];y=[];G=[[] for j in K];eq=0
 def obs(r):return np.r_[r[free],r[move].sum()]
 for t,L in enumerate(load[1:]):
  old=u.copy();prev=sum((m[j,k+1]*(K[j]@du[-k-1]) for j in range(3) for k in range(t)),np.zeros(nd));c=prev-C@old;u[bd]=0;u[move]=L
  for _ in range(30):
   f,H=nonlin(u);r=C@u+c+f
   if max(abs(r[free]))<1e-12:break
   u[free]-=spsolve((C+H)[free,:][:,free],r[free])
  else:raise RuntimeError('Newton failure')
  d=u-old;du.append(d);y.append(obs(r));eq=max(eq,max(abs(r[free])))
  for j,k in enumerate(K):G[j].append(obs(k@d))
 nr=len(free)+1;A=np.zeros((steps*nr,3*steps))
 for t in range(steps):
  for j in range(3):A[t*nr:(t+1)*nr,j*steps:j*steps+t+1]=np.array(G[j])[t::-1].T
 return A,np.concatenate(y),eq
if __name__=='__main__':
 from production import solve
 out=[]
 for geom in ['hole','notch']:
  z=np.load(P.parent/'cm04_core'/f'q1_{geom}_300.npz');A,y,e=run(12,geom);r=solve(A,y,M=(5,5,5),tol=7e-8);A3,y3,e3=run(12,geom,order=3);r3=solve(A3,y3,M=(5,5,5),tol=7e-8);a=dict(geometry=geom,A_error=float(max(abs(A-z['A']).ravel())),y_error=float(max(abs(y-z['y']))),equilibrium=e,exact_quad_A_change=float(max(abs(A-A3).ravel())),exact_quad_y_change=float(max(abs(y-y3))),exact_quad_equilibrium=e3,match={k:r[k] for k in ['raw_lower','raw_upper','status','seconds']},higher_quad={k:r3[k] for k in ['raw_lower','raw_upper','status','seconds']});out.append(a);print(a,flush=True)
 (P/'nonlinear.json').write_text(json.dumps(out,indent=2))
