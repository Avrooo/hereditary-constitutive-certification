"""Independent objective/normal-equation and rational certificate replay."""
from pathlib import Path
import csv,json,sys,ast
from fractions import Fraction as F
import numpy as np
P=Path(__file__).resolve().parent;BASE=P.parent/'cm07_b';sys.path.insert(0,str(BASE));from base import projected,weights,targets
from solver_progress import f_bounds,support,S

def replay(A,y,d):
 T=A.shape[1];ai=np.rint(A*S).astype('int64');yi=np.rint(y*S).astype('int64');atoms=[(F(q),F(w)) for q,w in d['atoms'][0]];assert sum(w*f_bounds(q)[1] for q,w in atoms)<=4
 m=[sum(w*q**j for q,w in atoms) for j in range(T)];up=max(abs(F(int(yi[i]),S)-sum(F(int(v),S)*w for v,w in zip(row,m))) for i,row in enumerate(ai));assert up<=F(d['rounded_upper'])
 low=F(0)
 if d['dual']:
  u=d['dual'];w=[F(v,u['den']) for v in u['w']];ix=u['indices'];assert sum(abs(v) for v in w)<=1;poly=[sum(wj*F(int(ai[i,k]),S) for i,wj in zip(ix,w)) for k in range(T)];wy=sum(wj*F(int(yi[i]),S) for i,wj in zip(ix,w));su,*_=support(poly,F(1,10**10),[F(i,32) for i in range(33)],limit=3000);low=max(F(0),wy-4*su)
 assert max(low,F(d['rounded_lower']))<=min(up,F(d['rounded_upper']));return float(low),float(up)

def run():
 replays=[]
 for f in sorted(P.glob('spatial_input_*.npz')):
  n,g=map(int,f.stem.split('_')[-2:]);a=np.load(f);d=json.load(open(P/f'spatial_cert_{n}_{g}.json'));l,u=replay(a['A'],a['y'],d);replays.append(dict(kind='spatial',n=n,gamma=g,lower=l,upper=u,reported_gap=d['gap']))
 for f in sorted(P.glob('mecr_cert_*.json')):
  n,nt,g=map(int,f.stem.split('_')[-3:]);z=np.load(BASE/f'fe_{n}_{nt}_{g}.npz');p=projected(z['U'],weights(n));aa=np.array([[p[k-s][i]-p[k-s-1][i] if s<k else F(0) for s in range(nt)] for k in range(1,nt+1) for i in range(2)],float);y=np.array([(a+b)/2 for k in range(1,nt+1) for a,b in targets(F(k,nt),g)],float);d=json.load(open(f));l,u=replay(aa,y,d);replays.append(dict(kind='scalar',n=n,gamma=g,lower=l,upper=u,reported_gap=d['gap']))
 out=[]
 for row in csv.DictReader(open(P/'spatial_mecr_results.csv')):
  n,g,kap=int(row['n']),int(row['gamma']),float(row['kappa']);d=np.load(P/f'spatial_input_{n}_{g}.npz');s=np.load(P/f'spatial_fields_{n}_{g}_{int(kap)}.npz');K,M,V=d['K'],d['M'],d['V'];Z=np.linalg.solve(K,d['load'].T).T;U=s['corrected_modal']@V.T;v=s['internal_modal'].reshape(n,4,-1)@V.T;A=v[:,:2];B=v[:,2:];m=np.array(ast.literal_eval(row['masses']));rates=np.array(ast.literal_eval(row['rates']));eta=m[1:]/rates;dt=1/n;assert sum(m)<=4
  r0=Z-B.sum(1)-m[0]*U;r=B-m[1:,None]*(U[:,None,:]-A);diff=np.diff(np.concatenate([np.zeros_like(A[:1]),A]),axis=0);diss=B-eta[:,None]*diff/dt
  en=.5*dt*(np.sum((r0@K)*r0)/m[0]+sum(np.sum((r[:,i]@K)*r[:,i])/m[i+1] for i in range(2)));di=.5*dt*sum(np.sum((diss[:,i]@K)*diss[:,i])/eta[i] for i in range(2));du=U-d['u'];dat=.5*kap*dt*np.sum((du@M)*du);obj=en+di+dat
  gU=dt*(-(r0+r.sum(1))@K+kap*du@M);gA=dt*r@K-diss@K;gA[:-1]+=diss[1:]@K;gB=dt*(-r0[:,None,:]/m[0]+r/m[1:,None]+diss/eta[:,None])@K
  stat=max(np.max(abs(gU)),np.max(abs(gA)),np.max(abs(gB)));eq=np.max(abs(Z@K-d['load']));assert abs(obj-float(row['total']))<1e-11;assert stat<1e-8 and eq<1e-12
  out.append(dict(n=n,gamma=g,kappa=kap,objective_replay=obj,objective_difference=abs(obj-float(row['total'])),stationarity=stat,equilibrium=eq))
 for nm,rows in [('certificate_replay',replays),('spatial_mecr_audit',out)]:
  with open(P/f'{nm}.csv','w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('replayed',len(replays),'certificates;',len(out),'spatial objectives; max stationarity',max(r['stationarity'] for r in out),'max equilibrium',max(r['equilibrium'] for r in out))
if __name__=='__main__':run()
