import zipfile,pathlib,json
from fractions import Fraction as F
from collections import defaultdict
import numpy as np,pandas as pd
from scipy.optimize import linprog
P=pathlib.Path(__file__).resolve().parent; ROOT=P.parent

def envelope(t,e,w):
    events=defaultdict(F)
    for i,wi in w.items():
        prev=F(0)
        for k in range(i,0,-1):
            ss=wi*(e[k]-e[k-1])/(t[k]-t[k-1]);events[t[i]-t[k]]+=ss-prev;prev=ss
        events[t[i]-t[0]]-=prev
    slope=val=last=h=F(0)
    for r,delta in sorted(events.items()):
        val+=slope*(r-last);h=max(h,val);slope+=delta;last=r
    assert slope==0
    return h,len(events)

def run(z,n):
    d=pd.read_csv(z.open(n));t=d['Time (s)'].to_numpy();e=d['Strain (%)'].to_numpy()/100;s=d['Stress (MPa)'].to_numpy();ref=np.median(s[(t>=9)&(t<=11)]);y=s/ref
    end=np.searchsorted(t,2.60);idx=np.unique(np.r_[np.arange(0,end,5),np.argmax(e[:end]),np.argmax(y[:end]),end-1]);lags=np.arange(0,2.601,.001);A=e[idx,None]-np.interp(t[idx,None]-lags[None,:],t[:end],e[:end]);nr=len(idx);nc=len(lags)
    active=list(np.arange(0,nc,25));active.append(nc-1)
    for it in range(50):
        a=A[:,active].T;Au=np.vstack([np.c_[a,-a,-np.ones(len(active))],np.r_[np.ones(2*nr),0][None,:]])
        sol=linprog(np.r_[-y[idx],y[idx],20],A_ub=Au,b_ub=np.r_[np.zeros(len(active)),1],A_eq=np.r_[np.ones(nr),-np.ones(nr),0][None,:],b_eq=[0],bounds=(0,None),method='highs');assert sol.success,sol.message
        w=sol.x[:nr]-sol.x[nr:2*nr];viol=w@A-sol.x[-1];add=[int(i) for i in np.argsort(viol)[-8:] if viol[i]>1e-9 and i not in active]
        if not add:break
        active+=add
    dd=pd.read_csv(z.open(n),dtype=str,nrows=int(np.searchsorted(t,11.01)+1));tt=[F(x) for x in dd['Time (s)'][:end]];ee=[F(x)/100 for x in dd['Strain (%)'][:end]];ss=[F(x) for x in dd['Stress (MPa)'][:end]];rv=sorted(F(dd['Stress (MPa)'].iloc[i]) for i in np.flatnonzero((t>=9)&(t<=11)));m=len(rv);refq=(rv[(m-1)//2]+rv[m//2])/2
    a=np.rint(w*10**9).astype(np.int64);a[np.argmax(abs(a))]-=a.sum();den=sum(abs(int(k)) for k in a);ww={int(i):F(int(k),den) for i,k in zip(idx,a) if k};assert sum(ww.values())==0 and sum(abs(v) for v in ww.values())==1
    h,nb=envelope(tt,ee,ww);wy=sum(wi*ss[i]/refq for i,wi in ww.items());lower=max(F(0),wy-20*h);last=max(ww);vmax=max(abs((ee[k]-ee[k-1])/(tt[k]-tt[k-1])) for k in range(1,last+1));combined=max(F(0),lower-F(5,100));timing=max(F(0),combined-40*vmax*F(1,1000));mincap=(wy-F(1,100))/h if h>0 and wy>F(1,100) else None
    mask=t>=10;th=t[mask]-t[mask][0];yh=y[mask];rates=np.r_[0,np.geomspace(1e-6,10,160)];sel=np.unique(np.r_[np.arange(min(120,len(th))),np.searchsorted(th,np.geomspace(max(th[1],1e-5),th[-1],1500)).clip(0,len(th)-1),len(th)-1]);B=np.exp(-th[sel,None]*rates);m2=len(sel);opt=linprog(np.r_[np.zeros(len(rates)),1],A_ub=np.vstack([np.c_[B,-np.ones(m2)],np.c_[-B,-np.ones(m2)]]),b_ub=np.r_[yh[sel],-yh[sel]],bounds=(0,None),method='highs');assert opt.success
    a=np.maximum(opt.x[:-1],0);act=a>1e-12;err=0
    for start in range(0,len(th),30000):
        sl=slice(start,start+30000);err=max(err,float(np.max(abs(np.exp(-th[sl,None]*rates[act])@a[act]-yh[sl]))))
    rec=dict(material=pathlib.Path(n).stem.replace('-relaxation',''),rows=len(d),reference_MPa=float(refq),peak_strain_pct=float(e.max()*100),max_obs_time_s=float(tt[last]),support_rows=len(ww),lag_breakpoints=nb,lag_support_upper=float(h),wy=float(wy),nominal_pct=float(100*lower),combined_pct=float(100*combined),timing_1ms_pct=float(100*timing),prefix_max_strain_rate=float(vmax),hold_error_pct=100*err,hold_active_modes=int(act.sum()),mincap_lower=float(mincap) if mincap is not None else None,cap_independent=(h==0 and wy>F(1,100)))
    cert=dict(material=rec['material'],filename=n,weights={str(i):str(wi) for i,wi in ww.items()},reference=str(refq),support_upper=str(h),dual_data=str(wy),lower=str(lower),max_prefix_slope=str(vmax),hold_origin_s=float(t[mask][0]),hold_rates=rates[act].tolist(),hold_masses=a[act].tolist(),hold_numerical_error=err)
    return rec,cert
if __name__=='__main__':
    z=zipfile.ZipFile(ROOT/'Stress relaxation.zip');rows=[];certs=[]
    for n in z.namelist():
        if not n.endswith('.csv'):continue
        a,b=run(z,n);rows.append(a);certs.append(b);pd.DataFrame(rows).to_csv(P/'elastomer_replay.csv',index=False);(P/'elastomer_certificates.json').write_text(json.dumps(certs,indent=2));print(a,flush=True)
