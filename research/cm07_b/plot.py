import pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
P=Path(__file__).resolve().parent
D=pd.read_csv(P/'traces.csv');S=pd.read_csv(P/'matched_spectral.csv');R=pd.read_csv(P/'residual_linear_summary.csv')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,ax=plt.subplots(2,2,figsize=(10.6,7.2),layout='constrained')
for g,c,m in [(0,'#176b91','o'),(20,'#b44930','s')]:
 for method,ls in [('adaptive','-'),('uniform_st','--')]:
  d=D[(D.kind=='forward')&(D.lab=='terminal')&(D.gamma==g)&(D.policy==method)]
  ax[0,0].plot(d.cumulative_cell_steps,d.width_bound,ls,marker=m,color=c,label=f'{"Linear" if g==0 else "Nonlinear"}, {"adaptive" if method=="adaptive" else "uniform"}')
ax[0,0].axhline(.08,c='0.35',ls=':',label='Width target 0.08');ax[0,0].set(xscale='log',yscale='log',xlabel='Cumulative element–time steps',ylabel='Guaranteed width bound',title='(a) Matched continuum accuracy');ax[0,0].legend(fontsize=8,frameon=False)
for g,c,m in [(0,'#176b91','o'),(20,'#b44930','s')]:
 d=D[(D.kind=='forward')&(D.lab=='terminal')&(D.gamma==g)&(D.policy=='adaptive')];i=np.arange(len(d));x=i+(g/20-.5)*.12;lo=d.continuum_lower.to_numpy();hi=d.continuum_upper.to_numpy();ax[0,1].errorbar(x,(lo+hi)/2,yerr=(hi-lo)/2,fmt=m,c=c,capsize=4,label='Linear' if g==0 else 'Nonlinear');ax[0,1].plot(x,d.lower,':',c=c,alpha=.7)
ax[0,1].axhline(.1,ls='--',c='0.3',label='Decision tolerance 0.1');ax[0,1].set(xticks=range(5),xticklabels=['4/4','8/4','16/4','16/8','32/8'],xlabel='Mesh divisions / time intervals',ylabel='Discrepancy',title='(b) Transferred intervals; discrete lower bounds dotted');ax[0,1].legend(fontsize=8,frameon=False)
f=S[S['mode']=='fixed'];a=S[S['mode']=='joint'];ax[1,0].loglog(f.rates,f.numerical_gap,'o-',c='#777777',label='Uniform spectral grid');ax[1,0].loglog(a.rates,a.numerical_gap,'D',c='#176b91',ms=8,label='Adaptive spectral master');ax[1,0].axhline(1e-6,c='0.35',ls=':',label='Numerical gap target');ax[1,0].set(xlabel='Spectral coordinates',ylabel='Verified numerical gap',title='(c) Off-grid control, 64 × 64 / 16');ax[1,0].legend(fontsize=8,frameon=False)
ax[1,1].semilogy(np.arange(len(R)),R.terminal_residual_allowance,'o-',label='Flux-residual contribution',c='#176b91');ax[1,1].semilogy(np.arange(len(R)),R.terminal_time_solve_allowance,'s-',label='Time-defect contribution',c='#b44930');ax[1,1].semilogy(np.arange(len(R)),R.interpolation_allowance,'^-',label='Between-node interpolation',c='#498c63');ax[1,1].semilogy(np.arange(len(R)),R.total_allowance,'D--',label='Total allowance',c='#444444');ax[1,1].set(xticks=range(4),xticklabels=['4/4','8/4','16/8','32/8'],xlabel='Mesh divisions / time intervals',ylabel='Continuum transfer allowance',title='(d) Strict residual pilot: linear material');ax[1,1].legend(fontsize=8,frameon=False,loc="upper right")
for a in ax.flat:a.grid(alpha=.18,which='major')
fig.savefig(P/'CM07_B_results.pdf',bbox_inches='tight');fig.savefig(P/'CM07_B_results.png',dpi=400,bbox_inches='tight')
