"""Subset re-optimization (same row scaling and caps); dual weights are not damage estimates."""
from pathlib import Path
import json,sys,numpy as np,csv
P=Path(__file__).parent;sys.path.insert(0,str(P.parent/'v3_stage3'))
from solver_progress import solve
from fractions import Fraction as F
from fe3d import W
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time
# Wait for generated data and result, with bounded local wait.
def load(name):
 for _ in range(120):
  try:
   a=json.loads((P/'hex_results.json').read_text());r=next(x for x in a if x['name']==name);return np.load(P/(name+'.npz')),r['result']
  except (StopIteration,FileNotFoundError,json.JSONDecodeError):time.sleep(1)
 raise RuntimeError(name)
out=[];maps=[]
for name in ['hex_4_0_1200','hex_4_1_1200','hex_8_0_1200','hex_8_1_1200']:
 z,r=load(name);A,y=z['A'],z['y'];p,e,free,inc=z['p'],z['e'],z['free'],z['incl'];nr=len(free)+1;T=len(y)//nr;rows=np.arange(len(y));k=rows//nr;sp=rows%nr;force=sp==nr-1;near=np.isin(free//3,np.unique(e[inc]));near_rows=np.r_[near,False][sp];w=np.zeros(len(y));d=r['dual'];w[d['indices']]=np.array(d['w'])/d['den'];absw=abs(w);total=absw.sum();nw=np.zeros(len(p));np.add.at(nw,free//3,absw.reshape(T,nr)[:,:-1].sum(axis=0));tm=absw.reshape(T,nr).sum(1);mw=np.array([float(sum(F(v)*F(q)**l for q,v in a)) for a in r['atoms'] for l in range(T)]);wr=w*(y-A@mw)
 summary=dict(name=name,dual_nonzero=int(np.count_nonzero(w)),force_weight=float(absw[force].sum()/total),near_weight=float(absw[near_rows].sum()/total),far_weight=float(absw[~near_rows&~force].sum()/total),near_nodal_row_fraction=float(near.mean()),temporal_weight=(tm/total).tolist(),dual_residual_sum=float(wr.sum()),nominal_lower=r['lower']);maps.append(summary)
 # Force-only, all nodal only, near+force, far+force, early history, last 4 steps, holds, ramps. All time history in A retained.
 hold=np.isclose(np.diff(z['load']),0);masks={'reaction_only':force,'nodal_only':~force,'near_plus_reaction':near_rows|force,'far_plus_reaction':~near_rows,'first_8':k<8,'last_4':k>=8,'hold_only':hold[k],'ramp_only':~hold[k]}
 seed=[[q for q,v in a] for a in r['atoms']]
 for label,mask in masks.items():
  rr=solve(A[mask],y[mask],W,tol=1e-6,maxiter=100,time_limit=5,seed=seed);out.append(dict(name=name,subset=label,nrows=int(mask.sum()),status=rr['status'],lower=rr['lower'],upper=rr['upper'],gap=rr['gap'],result=rr));print(name,label,rr['status'],rr['lower'],rr['upper'],flush=True)
  (P/'diagnostic_results.json').write_text(json.dumps(out,indent=2))
 (P/'certificate_maps.json').write_text(json.dumps(maps,indent=2))
 # map physical free-node locations, resultant shown separately; time map full certificate.
 fig=plt.figure(figsize=(9,3.6),layout='constrained');ax=fig.add_subplot(121,projection='3d');ax.scatter(*p.T,c='0.85',s=3,alpha=.3);sel=nw>0
 if sel.any():
  a=ax.scatter(*p[sel].T,c=nw[sel]/total,s=30+300*nw[sel]/total,cmap='viridis');fig.colorbar(a,ax=ax,shrink=.7,label='Fraction of total |w|')
 for coord in [.25,.75]:
  for other in [.25,.75]:
   ax.plot([.25,.75],[coord,coord],[other,other],c='0.45',lw=.8);ax.plot([coord,coord],[.25,.75],[other,other],c='0.45',lw=.8);ax.plot([coord,coord],[other,other],[.25,.75],c='0.45',lw=.8)
 ax.set(xlabel='x',ylabel='y',zlabel='z',title=f'Nodal certificate; force weight {summary["force_weight"]:.1%}');ax.set_box_aspect((1,1,1));ax2=fig.add_subplot(122);ax2.bar(np.arange(1,T+1),tm/total);ax2.set(xlabel='Observation time step',ylabel='Fraction of total |w|',title='Temporal certificate');ax3=ax2.twinx();ax3.plot(np.arange(1,T+1),z['load'][1:],'-o',c='0.35',ms=3);ax3.set_ylabel('Prescribed displacement');fig.savefig(P/(name+'_certificate.png'),dpi=180);plt.close(fig)
