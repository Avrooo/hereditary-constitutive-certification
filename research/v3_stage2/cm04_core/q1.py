"""Independent Q1 plane-strain FE; forward modal recursion, inverse direct quadrature of history.
Three spectra: deviatoric, volumetric, directional fiber stiffness.
"""
import numpy as np,json
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from pathlib import Path
from time import perf_counter
from joint import solve
P=Path(__file__).parent

def setup(n,kind):
 p=np.array([(i/n,j/n) for j in range(n+1) for i in range(n+1)])
 e=[]
 for j in range(n):
  for i in range(n):
   x=(i+.5)/n;y=(j+.5)/n
   if kind=='hole' and abs(x-.5)<.25 and abs(y-.5)<.25:continue
   if kind=='notch' and (x<.25 or x>.75) and abs(y-.5)<.25:continue
   a=j*(n+1)+i;e.append([a,a+1,a+n+2,a+n+1])
 e=np.array(e);used,iv=np.unique(e,return_inverse=True);p=p[used];e=iv.reshape(e.shape);nd=2*len(p);ix=(2*e[:,:,None]+np.arange(2)).reshape(-1,8)
 # actual Gauss quadrature, engineering shear
 B=[];wt=[];J0=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
 for xi in [-1/np.sqrt(3),1/np.sqrt(3)]:
  for eta in [-1/np.sqrt(3),1/np.sqrt(3)]:
   G=np.column_stack([J0[:,0]*(1+J0[:,1]*eta),J0[:,1]*(1+J0[:,0]*xi)])/4
   J=np.einsum('eia,ib->eab',p[e],G);grad=np.einsum('ia,eab->eib',G,np.linalg.inv(J));w=np.linalg.det(J);b=np.zeros((len(e),3,8));b[:,0,::2]=grad[:,:,0];b[:,1,1::2]=grad[:,:,1];b[:,2,::2]=grad[:,:,1];b[:,2,1::2]=grad[:,:,0];B.append(b);wt.append(w)
 B=np.stack(B,axis=1);wt=np.stack(wt,axis=1);axis=0 if kind=='hole' else 1;fixed=np.flatnonzero(p[:,axis]==0);move=2*np.flatnonzero(p[:,axis]==1);bd=np.r_[2*fixed,2*fixed+1,move,move+1];free=np.setdiff1d(np.arange(nd),bd)
 return p,e,ix,B,wt,bd,move,free

def run(n,kind,gamma,steps=16):
 t=perf_counter();p,e,ix,B,wt,bd,move,free=setup(n,kind);nd=2*len(p);I=np.broadcast_to(ix[:,:,None],(len(e),8,8)).ravel();J=np.broadcast_to(ix[:,None,:],(len(e),8,8)).ravel()
 def assemble(a):return coo_matrix((a.ravel(),(I,J)),shape=(nd,nd)).tocsr()
 # plane-strain three admissible fourth-order tensor directions, fiber at 30 degrees
 c,s=np.cos(np.pi/6),np.sin(np.pi/6);a=np.array([c*c,s*s,c*s]);D=[np.array([[4/3,-2/3,0],[-2/3,4/3,0],[0,0,1.]]),np.array([[1.,1,0],[1,1,0],[0,0,0]]),np.outer(a,a)];Ks=[assemble(np.einsum('eg,egia,ij,egjb->eab',wt,B,C,B)) for C in D]
 qs=[np.array([.19,.64,1]),np.array([.36,.88,1]),np.array([.28,.77,1])];ws=[np.array([.65,.45,.8]),np.array([.7,.4,1.2]),np.array([.5,.3,.6])];state=[np.zeros((3,nd)) for _ in D];T=sum(w.sum()*K for w,K in zip(ws,Ks));u=np.zeros(nd);U=[u.copy()];forces=[];eq=0
 load=np.interp(np.arange(steps+1)/steps,np.arange(9)/8,[0,.02,.045,.045,.015,-.025,-.025,.035,.05]);Jmetric=np.diag([1.,1.,.5]);
 def nonlin(u):
  strain=np.einsum('egij,ej->egi',B,u[ix]);v=strain*np.array([1,1,.5]);z=np.sum(strain*v,axis=2);f=gamma*np.einsum('eg,egij,egi->ej',wt,B,z[:,:,None]*v);h=gamma*(z[:,:,None,None]*Jmetric+2*v[:,:,:,None]*v[:,:,None,:]);return np.bincount(ix.ravel(),weights=f.ravel(),minlength=nd),assemble(np.einsum('eg,egia,egij,egjb->eab',wt,B,h,B))
 for L in load[1:]:
  old=u.copy();const=sum(K@((w*q)@z-w.sum()*old) for K,w,q,z in zip(Ks,ws,qs,state));u[bd]=0;u[move]=L
  for it in range(30):
   f,N=nonlin(u) if gamma else (np.zeros(nd),0);r=T@u+const+f
   if max(abs(r[free]))<1e-11:break
   u[free]-=spsolve((T+N)[free,:][:,free],r[free])
  else:raise RuntimeError('Newton')
  state=[q[:,None]*z+(u-old) for q,z in zip(qs,state)];forces.append(r.copy());U.append(u.copy());eq=max(eq,max(abs(r[free])))
 # Inverse observation assembly independently from quadrature (not multiplying the forward global stiffness matrices).
 du=np.diff(np.array(U),axis=0);Ghist=[];jerr=0
 for C,K in zip(D,Ks):
  Gh=[]
  for d in du:
   # direct weak-form integration using strain increments and nodal scatter
   strain=np.einsum('egij,ej->egi',B,d[ix]);stress=np.einsum('ij,egj->egi',C,strain);local=np.einsum('eg,egij,egi->ej',wt,B,stress);r=np.bincount(ix.ravel(),weights=local.ravel(),minlength=nd);jerr=max(jerr,max(abs(r-K@d)));Gh.append(np.r_[r[free],r[move].sum()])
  Ghist.append(np.array(Gh))
 A=np.zeros((steps*(len(free)+1),3*steps));y=np.concatenate([np.r_[r[free],r[move].sum()] for r in forces]);nr=len(free)+1
 for k in range(steps):
  for j in range(3):A[k*nr:(k+1)*nr,j*steps:j*steps+k+1]=Ghist[j][k::-1].T
 return A,y,{'n':n,'geometry':kind,'gamma':gamma,'steps':steps,'dofs':nd,'elements':len(e),'rows':len(y),'forward_eq_error':eq,'independent_assembly_difference':jerr,'assembly_seconds':perf_counter()-t}
if __name__=='__main__':
 out=[]
 for n in [12,24,48]:
  for geom in ['hole','notch']:
   for gamma in [0,300]:
    A,y,info=run(n,geom,gamma);r=solve(A,y,M=(5,5,5),tol=1e-7,mode='joint',maxiter=100);out.append(dict(info,**{'result':r}));print(info,{k:r[k] for k in ['lower','upper','gap','rows','columns','seconds','iterations','resolved_gap']},flush=True);(P/'q1.json').write_text(json.dumps(out,indent=2));
    if n==12:np.savez_compressed(P/f'q1_{geom}_{gamma}.npz',A=A,y=y)
