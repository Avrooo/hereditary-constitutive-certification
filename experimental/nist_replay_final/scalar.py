from pathlib import Path
import json,zipfile
import numpy as np,pandas as pd
from scipy.optimize import linprog
from numba import njit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent; B=P.parent
raw=pd.read_csv(B/'lcei_003_009_t02_r02 (1).csv',skiprows=[1]); raw.columns=raw.columns.str.strip()
map_=pd.read_csv(B/'lcei_003_009_t02_r02_frame_time_mapping (1).csv'); selection=pd.read_csv(B/'select_frames.csv')
t=raw.Time.to_numpy(); t=t-t[0]; sig=raw.TriggerFromArduinoSignal.to_numpy(); idx=np.flatnonzero((sig>.5)&np.r_[True,sig[:-1]<=.5]); m=map_[map_.stack_frame<36].copy(); assert np.array_equal(selection.image_no,m.raw_frame.iloc[:len(selection)])
obs=idx[m.raw_frame]; tt=t[obs]; force=raw.Load.to_numpy(); u=raw.Crosshead.to_numpy(); area=10.01*1.0433; y=force[obs]/area; e=(u-u[0])/45.
m['trigger_time']=tt;m['force_N']=force[obs];m['crosshead_mm']=u[obs];m['stress_MPa']=y
@njit
def histories(t,e,rates,obs):
 h=np.zeros((len(obs),len(rates))); x=np.zeros(len(rates)); k=1
 for i in range(1,len(t)):
  dt=t[i]-t[i-1]; de=e[i]-e[i-1]
  for j in range(len(rates)):
   a=rates[j]*dt; g=1. if a==0 else -np.expm1(-a)/a; x[j]=np.exp(-a)*x[j]+g*de
  if k<len(obs) and i==obs[k]:
   h[k]=x;k+=1
  if k==len(obs):break
 return h
rates=np.r_[0.,np.logspace(-6,4,201)]; H=histories(t,e,rates,obs); n=len(rates)
A=np.c_[H,np.ones(len(obs))]; c=np.r_[np.zeros(n+1),1.]; caps=np.r_[np.ones(n),0.,0.][None,:]
def fit(lo,hi):
 mat=np.vstack([np.c_[A,-np.ones(len(obs))],np.c_[-A,-np.ones(len(obs))],caps]); rhs=np.r_[hi,-lo,10.]
 res=linprog(c,A_ub=mat,b_ub=rhs,bounds=[(0,None)]*n+[(None,None),(0,None)],method='highs');assert res.success,res.message
 return res
lo=[];hi=[]
for x in tt:
 v=force[(t>=x-.1)&(t<=x+.1)]/area;lo.append(v.min()-.0089/area);hi.append(v.max()+.0089/area)
lo=np.array(lo);hi=np.array(hi)
results={}
for key,l,h in [('nominal',y,y),('window',lo,hi)]:
 res=fit(l,h); w=res.x[:n]; offset=res.x[n]; active=np.flatnonzero(w>0); pred=A@res.x[:-1]
 tr=t.astype(np.longdouble); er=e.astype(np.longdouble); pr=[]
 for k in obs:
  v=np.longdouble(offset)
  if k:
   dt=np.diff(tr[:k+1]); de=np.diff(er[:k+1]); lag=tr[k]-tr[1:k+1]
   for j in active:
    r=np.longdouble(rates[j]); a=r*dt; g=np.ones_like(a) if r==0 else -np.expm1(-a)/a
    v+=np.longdouble(w[j])*np.sum(np.exp(-r*lag)*g*de)
  pr.append(float(v))
 pr=np.array(pr);results[key]={'residual_MPa':float(max(0,np.max(pr-h),np.max(l-pr))), 'mass_MPa':float(w.sum()),'offset_MPa':float(offset),'rates':rates[active].tolist(),'masses':w[active].tolist(),'replay_diff_MPa':float(np.max(abs(pr-pred)))}
 m[key+'_prediction_MPa']=pr
m['force_window_low_MPa']=lo;m['force_window_high_MPa']=hi;m.to_csv(P/'synchronization.csv',index=False)
summary={'load_rows':len(raw),'trigger_edges':len(idx),'frames':len(obs),'max_nominal_time_difference_s':float(np.max(abs(tt-m.time))), 'peak_force_N':float(force.max()),'last_synchronized_force_N':float(force[obs[-1]]),'final_elapsed_s':float(tt[-1]),'scalar':results}
(P/'scalar_results.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
z=zipfile.ZipFile(B/'New folder (2).zip'); names=sorted([n for n in z.namelist() if '_fields_' in n],key=lambda n:float(n.split('_fields_')[1].split(' ')[0])); frames=[pd.read_csv(z.open(n),skiprows=5).set_index('id') for n in names];assert len(frames)==len(obs)
ids=frames[0].index
for f in frames[1:]:ids=ids.intersection(f.index)
ids=ids.sort_values();p=np.array([np.percentile(f.loc[ids].epsilon_y,[5,50,95]) for f in frames]); fig,ax=plt.subplots(2,1,figsize=(7,5),sharex=True,layout='constrained');ax[0].plot(tt[1:],force[obs][1:],'o-',label='Synchronized force');ax[0].plot(tt[1:],m.nominal_prediction_MPa[1:]*area,'--',label='Positive-spectrum fit');ax[0].set_ylabel('Force (N)');ax[0].legend(); ax[1].fill_between(tt[1:],p[1:,0],p[1:,2],alpha=.25,label='5th–95th percentile');ax[1].plot(tt[1:],p[1:,1],label='Median');ax[1].set_xscale('log');ax[1].set_ylabel('Axial DIC strain (%)');ax[1].set_xlabel('Trigger-derived elapsed time (s)');ax[1].legend();fig.savefig(P/'synchronized_history.png',dpi=220);fig.savefig(P/'synchronized_history.pdf');plt.close(fig)
