from pathlib import Path
import json,zipfile
import numpy as np,pandas as pd
from scipy.optimize import linprog
from scipy.spatial import Delaunay
from fractions import Fraction as Fr
P=Path(__file__).resolve().parent; B=P.parent
m=pd.read_csv(P/'synchronization.csv');tt=m.trigger_time.to_numpy()
z=zipfile.ZipFile(B/'New folder (2).zip'); names=sorted([n for n in z.namelist() if '_fields_' in n],key=lambda n:float(n.split('_fields_')[1].split(' ')[0])); frames=[pd.read_csv(z.open(n),skiprows=5).set_index('id') for n in names]; assert len(frames)==len(tt)
ids=frames[0].index
for f in frames[1:]:ids=ids.intersection(f.index)
ids=ids.sort_values(); X=frames[0].loc[ids,['x','y','z']].to_numpy(); xy=X[:,:2]; tri=Delaunay(xy).simplices; coords=xy[tri]; edges=np.linalg.norm(coords-np.roll(coords,1,axis=1),axis=2); u=coords[:,1]-coords[:,0];v=coords[:,2]-coords[:,0];area2=abs(u[:,0]*v[:,1]-u[:,1]*v[:,0]); quality=2*np.sqrt(3)*area2/(edges**2).sum(axis=1)
keep=(edges.max(axis=1)<.75)&(quality>.15); tri=tri[keep]; ar=area2[keep]/2; coords=xy[tri]; inv=np.linalg.inv(np.concatenate([np.ones((len(tri),3,1)),coords],axis=2)); grad=inv[:,1:,:].transpose(0,2,1)
edge=np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1); unique,counts=np.unique(edge,axis=0,return_counts=True); bd=np.unique(unique[counts==1]); xx=(xy-xy.min(axis=0))/np.ptp(xy,axis=0)
probes=[]
for a,b in [(1,1),(1,2),(2,1),(2,2),(1,3)]:
 s=np.sin(a*np.pi*xx[:,0])*np.sin(b*np.pi*xx[:,1]);s[bd]=0
 for j in [0,1]:
  v=np.zeros((len(ids),3));v[:,j]=s;probes.append(v)
V=np.array(probes); G=np.einsum('veip,eia->vepa',V[:,tri,:],grad)
U=np.array([f.loc[ids,['displacement_x','displacement_y','displacement_z']].to_numpy() for f in frames]); F=np.einsum('teip,eia->tepa',U[:,tri,:],grad); F[:,:,:2,:]+=np.eye(2)
E=.5*(np.einsum('tepa,tepb->teab',F,F)-np.eye(2)); dE=np.diff(E,axis=0); trE=np.trace(dE,axis1=-2,axis2=-1); vol=.5*trE[...,None,None]*np.eye(2); dev=dE-vol
coef=np.zeros((2,36,10,35));
for k in range(1,36):
 T=np.einsum('vepa,epb->veba',G,F[k]); T*=ar[None,:,None,None]/ar.sum()
 for j,M in enumerate([dev,vol]):coef[j,k,:,:k]=np.einsum('veab,leab->vl',T,M[:k])
S=10**12; ci=np.rint(coef*S).astype(np.int64); ticks=np.rint(tt*100).astype(int); assert np.all(np.diff(ticks)>0)
breaks=np.unique(np.concatenate([ticks[k]-ticks[:k+1] for k in range(36)])); C=np.zeros((2,len(breaks),360));
for k in range(1,36):
 l=ticks[k]-ticks[1:k+1];r=ticks[k]-ticks[:k]; frac=np.clip((breaks[:,None]-l)/(r-l),0,1)
 for j in range(2):C[j,:,10*k:10*(k+1)]=frac@(ci[j,k,:,:k].T/S)
M=C.reshape(-1,360); useful=np.max(abs(M),axis=1)>1e-16; M=M[useful]; end=C[:,-1,:]; scales=np.max(abs(M),axis=1); N=M/scales[:,None]; ends=end/np.max(abs(end),axis=1)[:,None]
AA=np.vstack([np.c_[-N,N,np.full(len(N),.001)],np.c_[-ends,ends,np.ones(2)],np.r_[np.ones(720),0][None,:]])
bb=np.r_[np.zeros(len(N)+2),1.]; rr=linprog(np.r_[np.zeros(720),-1.],A_ub=AA,b_ub=bb,bounds=[(0,None)]*721,method='highs'); print('LP',rr.message,rr.fun,flush=True);assert rr.success
w=rr.x[:360]-rr.x[360:720]; wi=np.rint(w*10**10).astype(np.int64); norm=int(np.abs(wi).sum()); active=np.flatnonzero(wi); assert norm>0
mins=[]; eq=[]
for j in range(2):
 values=[]
 for b in breaks:
  val=Fr(0)
  for a in active:
   k,v=divmod(int(a),10)
   for l in range(k):
    ll=int(ticks[k]-ticks[l+1]); r=int(ticks[k]-ticks[l]); numerator=min(max(int(b)-ll,0),r-ll)
    if numerator:val+=Fr(int(wi[a])*int(ci[j,k,v,l])*numerator,norm*S*(r-ll))
  values.append(val)
 mins.append(min(values));eq.append(values[-1])
print('INTERIOR',len(tri),len(active),[float(v) for v in mins],[float(v) for v in eq],flush=True)
valid=all(v>=0 for v in mins) and min(eq)>0
result={'triangles':len(tri),'boundary_nodes':len(bd),'common_points':len(ids),'rows':360,'lag_breakpoints':len(breaks),'active_rows':len(active),'min_cumulative_exact':[str(v) for v in mins],'equilibrium_exact':[str(v) for v in eq],'equilibrium_float':[float(v) for v in eq],'certificate_valid_on_rounded_arrays':valid,'equilibrium_fraction_0p1_margin_kPa':float(100*min(eq)) if valid else 0.,'row_normalization':'reference projected area average; dev and vol projection tensors; no boundary force','time_lattice_s':.01,'coefficient_lattice':1/S,'weight_numerators':wi[active].tolist(),'weight_rows':active.tolist(),'weight_denominator':norm,'mesh_filter':{'maximum_edge_mm':.75,'minimum_quality':.15}}
(P/'interior_results.json').write_text(json.dumps(result,indent=2)); np.savez_compressed(P/'interior_arrays.npz',coefficients=ci,ticks=ticks,weights=wi,triangles=tri,ids=ids.to_numpy());print(json.dumps(result,indent=2))
