"""Recover archived triangular displacement increments from stored weak-equilibrium coefficients.
Only accept mesh/order if ALL observed coefficients match to floating-point roundoff.
This is data reconstruction, not a new constitutive experiment.
"""
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from itertools import product
import json
P=Path(__file__).resolve().parent;I=P/'inputs'
D=[np.array([[4/3,-2/3,0],[-2/3,4/3,0],[0,0,1.]]),np.array([[1.,1,0],[1,1,0],[0,0,0]])]
loads={'hole':np.array([0,.01,.025,.05,.05,.05,.02,0,.03,.05,.05]),'notch':np.array([0,.02,.04,.02,0,-.02,-.04,0,.03,.05,.01])}
def setup(geom,order,diag):
 n=10;p=np.array([(i/n,j/n) for j in range(n+1) for i in range(n+1)]) if order==0 else np.array([(i/n,j/n) for i in range(n+1) for j in range(n+1)]);e=[]
 def ix(i,j):return j*(n+1)+i if order==0 else i*(n+1)+j
 for j in range(n):
  for i in range(n):
   x=(i+.5)/n;y=(j+.5)/n
   if geom=='hole' and abs(x-.5)<.18 and abs(y-.5)<.18:continue
   if geom=='notch' and (x<.2 or x>.8) and abs(y-.5)<.12:continue
   a,b,c,d=[ix(*ij) for ij in [(i,j),(i+1,j),(i+1,j+1),(i,j+1)]];k=diag if diag<2 else (i+j+diag)%2
   e.extend([(a,b,c),(a,c,d)] if k==0 else [(a,b,d),(b,c,d)])
 e=np.array(e);used,inv=np.unique(e,return_inverse=True);e=inv.reshape(e.shape);p=p[used];nd=2*len(p);xy=p[e];M=np.concatenate([np.ones((len(e),3,1)),xy],axis=2);G=np.linalg.inv(M)[:,1:,:].transpose(0,2,1);areas=np.abs(np.linalg.det(M))/2;B=np.zeros((len(e),3,6));B[:,0,::2]=G[:,:,0];B[:,1,1::2]=G[:,:,1];B[:,2,::2]=G[:,:,1];B[:,2,1::2]=G[:,:,0];ixs=(2*e[:,:,None]+np.arange(2)).reshape(-1,6);r=np.broadcast_to(ixs[:,:,None],(len(e),6,6));c=np.broadcast_to(ixs[:,None,:],(len(e),6,6));Ks=[coo_matrix((np.einsum('e,eia,ij,ejb->eab',areas,B,C,B).ravel(),(r.ravel(),c.ravel())),shape=(nd,nd)).tocsr() for C in D]
 return p,e,B,ixs,Ks

def rec(geom,kind,order,diag,axis,layout,scale):
 p,e,B,ix,Ks=setup(geom,order,diag);fixed=np.flatnonzero(np.isclose(p[:,axis],0));driven=np.flatnonzero(np.isclose(p[:,axis],1));bd=(2*np.r_[fixed,driven][:,None]+np.arange(2)).ravel();move=2*driven;free=np.setdiff1d(np.arange(2*len(p)),bd)
 if layout:free=np.r_[free[free%2==0],free[free%2==1]]
 A=np.load(I/f'field_{geom}_{kind}.npz')['A'];nr=len(free)+1
 if len(A)!=nr*10:return 1e3,None
 K=Ks[0]+Ks[1];fac=splu(K[free,:][:,free].tocsc());U=[np.zeros(2*len(p))];errors=[]
 for k,L in enumerate(np.diff(loads[geom])):
  rhs=A[k*nr:(k+1)*nr-1,0]+A[k*nr:(k+1)*nr-1,10];u=np.zeros(2*len(p));u[move]=L;u[free]=fac.solve(rhs-(K@u)[free]);U.append(U[-1]+u)
  for j,Kj in enumerate(Ks):
   g=Kj@u;target=A[k*nr:(k+1)*nr,j*10];pred=np.r_[g[free],g[move].sum()/scale(len(move))];errors.append(np.max(np.abs(target-pred)))
 return max(errors),dict(p=p,e=e,U=np.array(U),B=B,ix=ix,load=loads[geom])
if __name__=='__main__':
 meta={}
 for geom in ['hole','notch']:
  choices=[]
  for order,diag,axis,layout in product(range(2),range(4),range(2),range(2)):
   for s in [np.sqrt,lambda n:1]:
    err,_=rec(geom,'linear',order,diag,axis,layout,s);choices.append((err,order,diag,axis,layout,s))
  best=min(choices,key=lambda x:x[0]);print(geom,best[:5],flush=True);assert best[0]<1e-9, 'Triangle reconstruction not verified'
  for kind in ['linear','nonlinear']:
   err,z=rec(geom,kind,*best[1:]);print(geom,kind,err,flush=True);assert err<1e-9;np.savez_compressed(I/f'tri_reconstructed_{geom}_{kind}.npz',**z);meta[f'{geom}_{kind}']={'max_coeff_error':float(err),'order':best[1],'diagonal':best[2],'axis':best[3],'layout':best[4],'reaction_normalization':'sqrt' if best[5]==np.sqrt else 'none','elements':len(z['e']),'nodes':len(z['p'])}
 for key, record in meta.items():
  a=np.load(I/f'field_{key}.npz')['A'].reshape(10,-1,20);mx=0.0
  for j in range(2):
   for lag in range(10):
    target=np.zeros_like(a[:,:,j*10]);target[lag:]=a[:10-lag,:,j*10];mx=max(mx,float(np.max(np.abs(a[:,:,j*10+lag]-target))))
  assert mx<1e-12;record['archived_lag_consistency_error']=mx
 (P/'triangle_recovery.json').write_text(json.dumps(meta,indent=2))
