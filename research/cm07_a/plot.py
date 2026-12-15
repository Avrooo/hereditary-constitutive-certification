import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
P=Path(__file__).parent;r=pd.read_csv(P/'verified_results.csv');r=r[(r.observations=='terminal') & (((r.n==4)&(r.nt==4))|((r.n==8)&(r.nt==8))|((r.n==16)&(r.nt==16))|((r.n==24)&(r.nt==16)))];plt.rcParams.update({'font.size':10,'pdf.fonttype':42});fig,axs=plt.subplots(1,2,figsize=(9.2,3.8),layout='constrained')
for ax,g,title in zip(axs,[0,20],['(a) Compatible generating law','(b) Nonlinear generating law']):
 d=r[r.gamma==g].sort_values('n');y=np.arange(len(d));ax.hlines(y,d.tight_lower,d.tight_upper,lw=2,color='#0072B2',label='Continuum interval');ax.scatter(d.tight_lower,y,c='#0072B2',marker='|',s=100);ax.scatter(d.tight_upper,y,c='#0072B2',marker='|',s=100);ax.scatter((d.discrete_lower+d.discrete_upper)/2,y,marker='D',s=31,c='#D55E00',label='Discrete discrepancy',zorder=3);ax.axvline(.1,ls='--',c='#555555',label='Decision tolerance');ax.axvline(d.reference.iloc[0],ls=':',c='#009E73',lw=2,label='Exact continuum discrepancy');ax.set(yticks=y,yticklabels=[f'{n} × {n}, {t} steps' for n,t in zip(d.n,d.nt)],xlabel='Normalized discrepancy',title=title,xlim=(-.025,1.25));ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.spines[['top','right']].set_visible(False)
axs[0].legend(loc='lower right',fontsize=8,frameon=False);fig.savefig(P/'continuum_intervals.pdf');fig.savefig(P/'continuum_intervals.png',dpi=450)
