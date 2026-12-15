from pathlib import Path
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd,numpy as np
P=Path(__file__).parent;B=P.parent/'cm07_b';plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.labelsize':10,'figure.dpi':150})
fig,axs=plt.subplots(2,2,figsize=(9.0,6.2),layout='constrained');a,b,c,d=axs.flat
x=pd.read_csv(P/'goal_results.csv');r=pd.read_csv(B/'residual_linear_summary.csv');x=x[x.observations=='terminal'].merge(r,on=['n','nt']).sort_values('n');i=np.arange(len(x));a.semilogy(i,x.total_allowance,'s--',label='Global residual allowance',color='#d55e00');a.semilogy(i,x.goal_allowance,'o-',label='Goal-specific allowance',color='#0072b2');a.set(xticks=i,xticklabels=[f'{n}/{t}' for n,t in zip(x.n,x.nt)],xlabel='Mesh divisions / time steps',ylabel='Transfer allowance',title='(a) Known-law linear estimator');a.legend(frameon=False,fontsize=8);a.grid(axis='y',alpha=.2)
r=pd.read_csv(P/'near_threshold.csv');r=r[r.offset==0].sort_values(['n','nt']);i=np.arange(len(r));D=205/1617
b.errorbar(i,(r.lower+r.upper)/2,yerr=(r.upper-r.lower)/2,fmt='o',capsize=3,color='#0072b2');b.axhline(D,color='k',lw=1,label='Exact discrepancy');b.axhspan(D-.005,D+.005,color='#d55e00',alpha=.14,label=r'$D_c\pm0.005$');b.set(xticks=i,xticklabels=[f'{n}/{t}' for n,t in zip(r.n,r.nt)],xlabel='Mesh divisions / time steps',ylabel='Continuum interval',title='(b) Threshold proximity');b.tick_params(axis='x',rotation=45);b.legend(frameon=False,fontsize=8)
m=pd.read_csv(P/'spatial_mecr_results.csv');
for n,clr in [(4,'#0072b2'),(8,'#009e73'),(16,'#d55e00')]:
 z=m[(m.n==n)&(m.gamma==20)];c.loglog(z.kappa,z.max_u_correction,'o-',color=clr,label=f'{n} × {n}');d.loglog(z.kappa,z.total,'o-',color=clr,label=f'{n} × {n}, nonlinear');z=m[(m.n==n)&(m.gamma==0)];d.loglog(z.kappa,z.total,'s--',color=clr,alpha=.8,label=f'{n} × {n}, linear')
c.set(xlabel='MECR data weight $\u03ba$',ylabel='Maximum nodal correction',title='(c) Reconstructed kinematics');c.legend(frameon=False,fontsize=8);d.set(xlabel='MECR data weight $\u03ba$',ylabel='MECR objective',title='(d) Constitutive-data mismatch');d.legend(frameon=False,fontsize=7,ncol=2);c.grid(alpha=.18);d.grid(alpha=.18)
for a in axs.flat:a.title.set_fontweight('semibold');a.title.set_fontsize(10)
fig.savefig(P/'CM07_CDE_results.pdf');fig.savefig(P/'CM07_CDE_results.png',dpi=450)
