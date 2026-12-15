import numpy as np,time,json
from pathlib import Path
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.optimize import least_squares
from model import setup,run
from robust import Q,W,CAP,g,LOAD,obs,certificate
P=Path(__file__).parent
class Forward:
 def __init__(self,n,geom):
  p,e,ix,B,wt,bd,move,free=setup(n,geom);self.nd=nd=2*len(p);self.bd=bd;self.move=move;self.free=free;I=np.broadcast_to(ix[:,:,None],(len(e),8,8)).ravel();J=np.broadcast_to(ix[:,None,:],(len(e),8,8)).ravel();c,s=np.cos(np.pi/6),np.sin(np.pi/6);a=np.array([c*c,s*s,c*s]);D=[np.array([[4/3,-2/3,0],[-2/3,4/3,0],[0,0,1.]]),np.array([[1.,1,0],[1,1,0],[0,0,0]]),np.outer(a,a)];self.K=[coo_matrix((np.einsum('eg,egia,ij,egjb->eab',wt,B,C,B).ravel(),(I,J)),shape=(nd,nd)).tocsr() for C in D];self.calls=0
 def evaluate(self,x,load):
  self.calls+=1;z=x.reshape(3,5);q=np.c_[z[:,:2],np.ones(3)];mass=np.exp(np.c_[z[:,2:],np.zeros(3)]);mass=CAP[:,None]*mass[:,:3]/mass.sum(axis=1)[:,None];w=mass*g(q);T=sum(v.sum()*k for v,k in zip(w,self.K));lu=splu(T[self.free,:][:,self.free].tocsc());u=np.zeros(self.nd);state=np.zeros((3,3,self.nd));U=[];Y=[]
  for L in load[1:]:
   old=u.copy();const=sum(k@((a*b)@v-a.sum()*old) for k,a,b,v in zip(self.K,w,q,state));u[self.bd]=0;u[self.move]=L;u[self.free]-=lu.solve((T@u+const)[self.free]);r=T@u+const;state=q[:,:,None]*state+(u-old);U.append(u[self.free].copy());Y.append(r[self.move].sum())
  return np.array(U),np.array(Y)
# Same predeclared pointwise tolerances used to test all forward fits and screen.
DU=2e-6;DF=2e-5;out=[];rng=np.random.default_rng(762)
starts=[np.c_[np.tile([.25,.75],(3,1)),rng.uniform(-.2,.2,(3,3))].ravel(),np.c_[np.tile([.4,.85],(3,1)),rng.uniform(-.6,.6,(3,3))].ravel()];lo=np.tile([.005,.005,-10,-10,-10],3);hi=np.tile([.999,.999,10,10,10],3)
for geom in ['hole','notch']:
 f=Forward(12,geom)
 for gamma in [0,300]:
  U,Y,B,bd,free,*_=run(12,geom,gamma,steps=len(LOAD)-1,load=LOAD);u0=U[1:,free];y0=Y[:,-1];t=time.perf_counter();A=obs(U,B);y=Y.ravel();r=certificate([A],[y]);w=np.array(r['w'],float)/r['den'];nr=Y.shape[1];# Displacement error only in free DOFs, exact initial and Dirichlet loading.
  budget=np.tile(2*DU*np.sum(CAP[:,None]*np.sum(abs(B[:,:,free]),axis=2),axis=0),len(Y));budget[nr-1::nr]+=DF;penalty=float(abs(w)@budget);L=max(0,r['lower']-penalty-1e-10);screen=time.perf_counter()-t
  def fun(x):
   u,v=f.evaluate(x,LOAD);return np.r_[(u-u0).ravel()/DU,(v-y0)/DF]
  attempts=[]
  for x in ([] if L>0 and __import__('os').environ.get('SCREEN')=='1' else starts):
   c=f.calls;t=time.perf_counter();res=least_squares(fun,x,bounds=(lo,hi),max_nfev=70,ftol=1e-9,xtol=1e-9,gtol=1e-9);e=fun(res.x);attempts.append(dict(seconds=time.perf_counter()-t,forward_calls=f.calls-c,nfev=res.nfev,max_scaled_residual=float(max(abs(e))),rms_scaled=float(np.sqrt(np.mean(e**2))),termination=int(res.status)))
  a=dict(geometry=geom,gamma=gamma,screen_seconds=screen,nominal_lower=r['lower'],uncertainty_penalty=penalty,robust_lower=L,rejected=L>0,attempts=attempts,dofs=f.nd);out.append(a);print(geom,gamma,L,screen,attempts,flush=True);(P/('calibration12_screened.json' if __import__('os').environ.get('SCREEN')=='1' else 'calibration12_extended.json')).write_text(json.dumps(out,indent=2))
print('baseline',sum(a['seconds'] for x in out for a in x['attempts']),'screen plus surviving fits',sum(x['screen_seconds']+sum(a['seconds'] for a in x['attempts'] if not x['rejected']) for x in out),flush=True)
