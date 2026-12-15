"""Trilinear hexahedral FE, two-phase hereditary material, engineering shear."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from time import perf_counter
D0=np.zeros((6,6)); D0[:3,:3]=2*(np.eye(3)-np.ones((3,3))/3);D0[3:,3:]=np.eye(3)
D1=np.zeros((6,6));D1[:3,:3]=1
D=[D0,D1,D0,D1];Q=[np.array(q) for q in [[.19,.64,1],[.36,.88,1],[.12,.58,1],[.27,.81,1]]];M=[np.array(m) for m in [[.65,.45,.8],[.7,.4,1.2],[1.2,.8,1.6],[1.4,.75,2.]]];W=[float(1.01*sum(m[i]*(-np.log(x)/(1-x) if x<1 else 1) for i,x in enumerate(q))) for m,q in zip(M,Q)]
def setup(n,drive):
 p=np.array([(i/n,j/n,k/n) for k in range(n+1) for j in range(n+1) for i in range(n+1)]);N=n+1
 off=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]]);e=np.array([i+j*N+k*N*N+off@np.array([1,N,N*N]) for k in range(n) for j in range(n) for i in range(n)])
 incl=np.all(abs(p[e].mean(1)-.5)<.25,axis=1);ix=(3*e[:,:,None]+np.arange(3)).reshape(-1,24);sg=2*off-1;B=[]
 for x in np.array(np.meshgrid(*[[-1/np.sqrt(3),1/np.sqrt(3)]]*3)).reshape(3,-1).T:
  g=np.column_stack([sg[:,a]*np.prod(1+sg[:,np.arange(3)!=a]*x[np.arange(3)!=a],axis=1)/8 for a in range(3)])*2*n
  b=np.zeros((6,24));b[0,0::3]=g[:,0];b[1,1::3]=g[:,1];b[2,2::3]=g[:,2];b[3,0::3]=g[:,1];b[3,1::3]=g[:,0];b[4,1::3]=g[:,2];b[4,2::3]=g[:,1];b[5,0::3]=g[:,2];b[5,2::3]=g[:,0];B.append(b)
 B=np.array(B);wt=(2*n)**-3;nd=3*len(p);bd=(3*np.flatnonzero((p[:,0]==0)|(p[:,0]==1))[:,None]+np.arange(3)).ravel();move=3*np.flatnonzero(p[:,0]==1)+drive;free=np.setdiff1d(np.arange(nd),bd);I=np.broadcast_to(ix[:,:,None],(len(e),24,24)).ravel();J=np.broadcast_to(ix[:,None,:],(len(e),24,24)).ravel()
 def assemble(a):return coo_matrix((a.ravel(),(I,J)),shape=(nd,nd)).tocsr()
 masks=[~incl,~incl,incl,incl];Ks=[assemble(mask[:,None,None]*wt*np.einsum('gia,ij,gjb->ab',B,C,B)[None,:,:]) for mask,C in zip(masks,D)]
 return p,e,ix,incl,B,wt,bd,move,free,masks,Ks,assemble

def observation(U,geom):
 p,e,ix,incl,B,wt,bd,move,free,masks,Ks,assemble=geom;nd=3*len(p);steps=len(U)-1;nr=len(free)+1;G=[];err=0
 for C,mask,K in zip(D,masks,Ks):
  gh=[]
  for du in np.diff(U,axis=0):
   strain=np.einsum('gij,ej->egi',B,du[ix]);stress=np.einsum('ij,egj->egi',C,strain);local=wt*np.einsum('gij,egi->ej',B,stress)*mask[:,None];v=np.bincount(ix.ravel(),weights=local.ravel(),minlength=nd);err=max(err,float(np.max(abs(v-K@du))));gh.append(np.r_[v[free],v[move].sum()])
  G.append(np.array(gh))
 A=np.zeros((steps*nr,4*steps))
 for k in range(steps):
  for j in range(4):A[k*nr:(k+1)*nr,j*steps:j*steps+k+1]=G[j][k::-1].T
 return A,err

def run(n,drive,gamma,steps=12):
 start=perf_counter();geom=setup(n,drive);p,e,ix,incl,B,wt,bd,move,free,masks,Ks,assemble=geom;nd=3*len(p);u=np.zeros(nd);U=[u.copy()];state=[np.zeros((3,nd)) for _ in D];K0=sum(m.sum()*K for m,K in zip(M,Ks));load=np.interp(np.arange(steps+1)/steps,np.arange(7)/6,[0,.045,.045,-.025,-.025,.055,.055]);metric=np.array([1,1,1,.5,.5,.5]);ii=ix[incl];eq=0;force=[];its=[]
 def nonlin(u):
  eps=np.einsum('gij,ej->egi',B,u[ii]);v=eps*metric;z=np.sum(eps*v,axis=2);fl=gamma*wt*np.einsum('gij,egi->ej',B,z[:,:,None]*v);f=np.bincount(ii.ravel(),weights=fl.ravel(),minlength=nd);h=gamma*(z[:,:,None,None]*np.diag(metric)+2*v[:,:,:,None]*v[:,:,None,:]);local=wt*np.einsum('gia,egij,gjb->eab',B,h,B,optimize=True);full=np.zeros((len(e),24,24));full[incl]=local;return f,assemble(full)
 for L in load[1:]:
  old=u.copy();const=sum(K@((m*q)@z-m.sum()*old) for K,m,q,z in zip(Ks,M,Q,state));u[bd]=0;u[move]=L
  for it in range(35):
   f,N=nonlin(u) if gamma else (np.zeros(nd),0);r=K0@u+const+f
   if np.max(abs(r[free]))<1e-11:break
   u[free]-=spsolve((K0+N)[free,:][:,free],r[free])
  else:raise RuntimeError('Newton failed')
  eq=max(eq,float(np.max(abs(r[free]))));its.append(it);state=[q[:,None]*z+(u-old) for q,z in zip(Q,state)];U.append(u.copy());force.append(r.copy())
 U=np.asarray(U);y=np.concatenate([np.r_[r[free],r[move].sum()] for r in force]);A,err=observation(U,geom);moments=np.concatenate([m@(q[:,None]**np.arange(steps)[None,:]) for m,q in zip(M,Q)]);linerr=float(np.max(abs(A@moments-y)))
 info=dict(n=n,drive=drive,gamma=gamma,steps=steps,dofs=nd,elements=len(e),inclusion_elements=int(incl.sum()),rows=len(y),eq_error=eq,assembly_error=err,known_spectrum_residual=linerr,newton_max=max(its),assembly_seconds=perf_counter()-start,caps=W)
 return dict(A=A,y=y,U=U,forces=np.array(force),p=p,e=e,incl=incl,free=free,move=move,load=load),info
