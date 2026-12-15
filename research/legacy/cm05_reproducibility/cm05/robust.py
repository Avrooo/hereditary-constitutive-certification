import numpy as np,itertools,sys,json,time
from pathlib import Path
from scipy.optimize import linprog
from fractions import Fraction as F
from model import run
P=Path(__file__).parent
sys.path.insert(0,str(P.parent/'cm04_5'));from physical import support,S
Q=np.array([[.19,.64,1],[.36,.88,1],[.28,.77,1]]);W=np.array([[.65,.45,.8],[.7,.4,1.2],[.5,.3,.6]])
def g(q):
 q=np.asarray(q,dtype=float);return np.divide(1-q,-np.log(q),out=np.ones_like(q),where=q!=1)
CAP=np.sum(W/g(Q),axis=1)*1.05
LOAD=np.array([0,.015,.035,.05,.05,.025,0,-.025,-.025,.025,.05,.05,.015])
def obs(U,B,pre=0):
 T=len(U)-1;nr=B.shape[1];G=np.einsum('jrn,kn->jkr',B,np.diff(U,axis=0));A=np.zeros(((T-pre)*nr,3*T))
 for k in range(pre,T):
  for j in range(3):A[(k-pre)*nr:(k-pre+1)*nr,j*T:j*T+k+1]=G[j,k::-1].T
 return A
# Relax union of coupled residual sets by convex hull. LP proposes w, exact support checks it.
def certificate(As,ys,caps=CAP,force=0.,grid=33):
 t=time.perf_counter();As=np.array(As);ys=np.array(ys);nv,R,C=As.shape;T=C//3;qs=np.r_[np.geomspace(.001,.04,5),np.linspace(.05,1,grid)];H=g(qs)[None,:]*qs[None,:]**np.arange(T)[:,None];n=len(qs);B=np.concatenate([np.concatenate([As[v,:,j*T:(j+1)*T]@H for j in range(3)],axis=1) for v in range(nv)],axis=1);N=B.shape[1];B=np.c_[B,-ys.T];mat=np.zeros((nv*3,N+nv+1))
 for v in range(nv):
  for j in range(3):mat[3*v+j,(3*v+j)*n:(3*v+j+1)*n]=1;mat[3*v+j,N+v]=-caps[j]
 res=linprog(np.r_[np.zeros(N+nv),1],A_ub=np.r_[np.c_[B,-np.ones(R)],np.c_[-B,-np.ones(R)],mat],b_ub=np.r_[np.broadcast_to(force,(R,)),np.broadcast_to(force,(R,)),np.zeros(nv*3)],A_eq=np.r_[np.zeros(N),np.ones(nv),0][None,:],b_eq=[1],bounds=(0,None),method='highs');assert res.success
 w=np.rint((res.ineqlin.marginals[:R]-res.ineqlin.marginals[R:2*R])*10**11).astype(np.int64);den=max(10**11,sum(abs(int(v)) for v in w));ai=np.rint(As*S).astype(np.int64);yi=np.rint(ys*S).astype(np.int64);capsF=list(map(lambda x:F(str(x)),caps));ls=[];qnodes=[F(i,16) for i in range(17)]
 for a,y in zip(ai,yi):
  p=[F(sum(int(x)*int(z) for x,z in zip(w,a[:,k]) if x),S*den) for k in range(C)];wy=F(sum(int(x)*int(z) for x,z in zip(w,y)),S*den);sp=sum(c*support(p[j*T:(j+1)*T],F(1,10**7),qnodes,F(0))[0] for j,c in enumerate(capsF));ls.append(wy-sp)
 rounding=(F(1,2*S)+F(1,10**12))*(1+T*sum(capsF));penalty=sum(F(abs(int(wi)),den)*F(str(bi)) for wi,bi in zip(w,np.broadcast_to(force,(R,))));lo=max(F(0),min(ls)-rounding-penalty);return dict(lower=float(lo),grid_hull_value=float(res.fun),seconds=time.perf_counter()-t,w=w.tolist(),den=den,vertex_bounds=[str(l) for l in ls],rounding=str(rounding),nvertices=nv)
if __name__=='__main__':
 rng=np.random.default_rng(501);out=[];mem=[]
 for geom in ['hole','notch']:
  for gamma in [0,300]:
   U,Y,B,bd,free,p,_=run(8,geom,gamma,steps=len(LOAD)-1,load=LOAD);y0=Y.ravel();A=obs(U,B);nr=Y.shape[1];x,y=p.T;E=np.zeros((2,*U.shape));z=x if geom=='hole' else y;l=y if geom=='hole' else x
   for j in range(2):
    E[j,:,j::2]=np.sin(np.arange(len(LOAD))[:,None]*np.pi/(len(LOAD)-1))*np.sin(np.pi*z)[None,:]*np.cos((j+1)*np.pi*l)[None,:];E[j,:,bd]=0
   for delta in [1e-5,1e-4,5e-4]:
    D=np.array([obs(e,B)*delta for e in E]);dy=np.zeros((2,len(y0)));dy[0,nr-1::nr]=delta*2*np.sin(np.arange(len(LOAD)-1));dy[1,nr-1::nr]=delta*2;zeta=rng.uniform(-1,1,2);An=A+np.einsum('j,jrc->rc',zeta,D);yn=y0+zeta@dy;noise=rng.uniform(-1e-6,1e-6,len(yn));noise.reshape(-1,nr)[:,:-1]=0;yn+=noise
    As=[An+np.einsum('j,jrc->rc',s,D) for s in itertools.product([-1,1],repeat=2)];ys=[yn+np.array(s)@dy for s in itertools.product([-1,1],repeat=2)];r=certificate(As,ys,force=1e-6);r0=certificate([An],[yn],force=1e-6);budvec=np.sum(np.abs(D).reshape(2,len(yn),3,-1)*CAP[None,None,:,None],axis=(0,2,3))+np.sum(abs(dy),axis=0);budget=np.max(budvec);box=certificate([An],[yn],force=budvec+1e-6);a=dict(rowwise_box_lower=box["lower"],geom=geom,gamma=gamma,delta=delta,naive_lower=r0['lower'],rowbox_lower=max(0,r0['lower']-budget),rowbox_budget=float(budget),**r);out.append(a);print('A',geom,gamma,delta,a['naive_lower'],a['rowbox_lower'],a['lower'],flush=True);(P/'robust.json').write_text(json.dumps(out,indent=2))
  for amp in [.015,.045]:
   load=np.r_[[0,amp,amp,0],LOAD[1:]];pre=3
   for gamma in [0,300]:
    U,Y,B,*_=run(8,geom,gamma,steps=len(load)-1,load=load);yc=Y[pre:].ravel();A=obs(U,B,pre);Az=obs(U[pre:],B);r0=certificate([Az],[yc],force=1e-6);D=np.zeros_like(U);D[1:pre]=U[1:pre]-np.linspace(0,1,pre+1)[1:pre,None]*U[pre];D*=.35;As=[obs(U+s*D,B,pre) for s in [-1,1]];r=certificate(As,[yc,yc],force=1e-6);known=certificate([A],[yc],force=1e-6);mem.append(dict(geom=geom,gamma=gamma,amp=amp,zero_memory_lower=r0['lower'],known_history_lower=known['lower'],**r));print('B',geom,gamma,amp,r0['lower'],r['lower'],flush=True);(P/'memory.json').write_text(json.dumps(mem,indent=2))
