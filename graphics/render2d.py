"""Regenerate planar, conceptual and quantitative figures from archived values."""
from pathlib import Path
import json,zipfile
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Rectangle,FancyArrowPatch
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,ScalarFormatter
from PIL import Image
P=Path(__file__).resolve().parent;I=P/'inputs';O=P/'figures';S=I/'v3_stage3';T=I/'v3_stage4';E=I/'experimental_replay';N=I/'nist_replay_final'
BLUE='#006da9'; RED='#c04d27'; GREEN='#00877d'; PURPLE='#8053a1'; NAVY='#234763'; GRAY='#66747e'; INK='#172b39'; GRID='#dce5e9'; GOLD='#d99529'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.labelsize':11,'axes.titlesize':12,'axes.titleweight':'semibold','xtick.labelsize':10,'ytick.labelsize':10,'legend.fontsize':10,'axes.linewidth':.8,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white','axes.facecolor':'white','text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK})
meta={}
def save(fig,name):
 fig.savefig(O/f'{name}.pdf',dpi=450,bbox_inches='tight',pad_inches=.07);fig.savefig(O/f'{name}.png',dpi=450,bbox_inches='tight',pad_inches=.07);Image.open(O/f'{name}.png').save(O/f'{name}.tiff',compression='tiff_lzw',dpi=(450,450));plt.close(fig)
def panel(a,k,title):a.set_title(f'({k})  {title}',loc='left',pad=7)
def grid(a,axis='y'):a.grid(axis=axis,which='major',c=GRID,lw=.65);a.set_axisbelow(True)
def cb(fig,cax,cm,lim,label):
 c=fig.colorbar(ScalarMappable(norm=Normalize(*lim),cmap=cm),cax=cax,orientation='horizontal');c.set_label(label);c.locator=MaxNLocator(nbins=4);c.update_ticks();c.outline.set_linewidth(.6)
def box(a,x,y,w,h,s,fc='#f0f5f8',ec='#9bb1c2',fs=10):
 a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.008,rounding_size=.016',fc=fc,ec=ec,lw=1));a.text(x+w/2,y+h/2,s,ha='center',va='center',fontsize=fs)
def arrow(a,x,y,X,Y,c=GRAY):a.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',mutation_scale=12,color=c,lw=1.2))
def conceptual():
 # Portrait overview, upper pair and broad workflow below. Diagrams indicate only set inclusion.
 fig=plt.figure(figsize=(9.2,10.0));g=fig.add_gridspec(2,2,height_ratios=[1,1.55],left=.07,right=.98,bottom=.025,top=.96,wspace=.32,hspace=.29)
 a=fig.add_subplot(g[0,0]);r=[x for x in json.load(open(S/'cluster_refit.json')) if x['kind']=='compatible'];i=np.arange(1,9);l=[v['lower'] for v in r];u=[v['all_rate_upper'] for v in r];a.vlines(i,u,l,color='#b6c5cc',lw=1.5);a.scatter(i,l,c=RED,marker='s',s=43,label=r'Compact grid: $L_{\rm grid}$');a.scatter(i,u,facecolors='white',edgecolors=GREEN,lw=1.5,s=49,label=r'All-rate class: $U_{\rm phys}$');a.axhline(1e-7,ls='--',c=GRAY);a.set(yscale='log',xticks=i,xlabel='Compatible planar benchmark',ylabel='Certified discrepancy endpoint',ylim=(1e-8,5e-5));a.legend(loc='upper left',frameon=False,fontsize=9);grid(a);panel(a,'a','Why calibration may fail');a.text(.98,.26,r'$\varepsilon=10^{-7}$',transform=a.transAxes,ha='right',color=GRAY,fontsize=9)
 b=fig.add_subplot(g[0,1]);b.set(xlim=(0,1),ylim=(0,1));b.axis('off');panel(b,'b','Nested constitutive classes')
 for x,y,w,h,c,l in [(.025,.31,.95,.65,'#dbe7f1',r'$K_{\rm lin}$: signed architecture'),(.10,.33,.80,.47,'#cce7f4',r'$K_{\rm pos}$: positive spectra'),(.18,.35,.64,.30,'#c5e8db',r'$K(W)$: stiffness caps'),(.27,.37,.46,.13,'#f8dba1',r'$K_{\rm grid}(W)$: finite grid')]:
  b.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.005,rounding_size=.05',fc=c,ec=NAVY,lw=1));b.text(.5,y+h-.05,l,ha='center',va='center',fontsize=10,weight='semibold')
 b.text(.5,.245,'Witness for larger class + separator for smaller class',ha='center',fontsize=9.3);b.text(.5,.15,r'$K_{\rm grid}(W)\subseteq K(W)\subseteq K_{\rm pos}\subseteq K_{\rm lin}$',ha='center',fontsize=11);b.text(.5,.06,'Passing establishes sampled-data compatibility only.',ha='center',fontsize=9.5,color=GRAY)
 a=fig.add_subplot(g[1,:]);a.set(xlim=(0,1),ylim=(0,1));a.axis('off');panel(a,'c','Adaptive mechanical–spectral certification')
 box(a,.035,.86,.43,.10,'Mechanical observations\nKinematics · forces · virtual fields');box(a,.535,.86,.43,.10,'Hereditary response space\nContinuous rates · physical admissibility');
 for x in [.25,.75]:arrow(a,x,.86,x,.825);a.plot([x,.5],[.82,.82],color=GRAY,lw=1.1)
 arrow(a,.5,.82,.5,.79);box(a,.17,.70,.66,.085,r'Restricted mechanical–spectral master $(I,Q_j)$',fc='#dfebf4',fs=12)
 for x in [.25,.75]:a.plot([.5,x],[.675,.675],c=GRAY,lw=1);arrow(a,x,.675,x,.64)
 a.plot([.5,.5],[.70,.675],c=GRAY,lw=1);box(a,.035,.535,.43,.10,'Primal witness $U$\nFull-observation residual verification',fc='#e4f1ef',ec='#90bcb3');box(a,.535,.535,.43,.10,'Dual separator $L$\nContinuous-rate support verification',fc='#faece5',ec='#d5a48f')
 for x in [.25,.75]:a.plot([x,x,.5],[.535,.506,.506],c=GRAY,lw=1)
 arrow(a,.5,.506,.5,.477);box(a,.135,.39,.73,.083,r'$U-L_0=\Delta_{\rm obs}+\Delta_{\rm master}+\Delta_{\rm spec}$',fc='#e4edf4',fs=13)
 arrow(a,.5,.39,.5,.36)
 for x,s in [(.035,'Observation gap\nAdd rows'),(.35,'Master gap\nImprove accuracy'),(.665,'Spectral gap\nRefine rates')]:box(a,x,.27,.30,.086,s,fc='#f4f7f9')
 a.plot([.965,.988,.988,.835],[.313,.313,.742,.742],c=BLUE,lw=1.3);arrow(a,.988,.742,.835,.742,BLUE)
 arrow(a,.5,.27,.5,.238);a.text(.5,.21,'Stop at decision, gap target or budget; apply justified uncertainty allowances',ha='center',fontsize=9.5,color=GRAY);arrow(a,.5,.188,.5,.15)
 for x,s,c in [(.035,'Compatible\n$U\\leq\\varepsilon$','#dcefe4'),(.35,'Unresolved\n$L\\leq\\varepsilon<U$','#f0f2f3'),(.665,'Incompatible\n$L>\\varepsilon$','#f7e0d7')]:box(a,x,.055,.30,.09,s,fc=c,fs=11)
 a.text(.5,.014,r'Related optimization: minimum stiffness scale $\alpha_*(\varepsilon)$.',ha='center',fontsize=10,color=GRAY);save(fig,'CMAME_Overview')
def planar_geometry():
 # reproduce Q1 setup from archived source's exact geometry and control points.
 src=(I/'q1.py').read_text();src=src.replace('from joint import solve','');ns={'__name__':'not_main','__file__':str(I/'q1.py')};exec(compile(src,'q1.py','exec'),ns)
 fig,axs=plt.subplots(1,3,figsize=(9.5,3.7),layout='constrained',gridspec_kw={'width_ratios':[1,1,1.2]})
 for j,geom in enumerate(['hole','notch']):
  p,e,*_=ns['setup'](12,geom);a=axs[j];a.add_collection(PolyCollection(p[e],facecolors='#d3e6f4',edgecolors='#6a9ab7',lw=.45));a.set_aspect('equal');a.set(xlim=(-.12,1.15),ylim=(-.12,1.15));a.axis('off');panel(a,'ab'[j],'Perforated tension' if j==0 else 'Double-notched shear')
  if j==0:
   a.plot([0,0],[0,1],c='#424c53',lw=5,solid_capstyle='butt');a.plot([1,1],[0,1],c=RED,lw=3)
   for y in [.2,.5,.8]:arrow(a,1,y,1.14,y,RED)
  else:
   a.plot([0,1],[0,0],c='#424c53',lw=5,solid_capstyle='butt');a.plot([0,1],[1,1],c=RED,lw=3)
   for x in [.15,.45,.75]:arrow(a,x,1.05,x+.14,1.05,RED)
  a.text(.5,-.075,'12 × 12 background mesh',ha='center',fontsize=9.4)
 a=axs[2];t=np.arange(17)/16;l=np.interp(t,np.arange(9)/8,[0,.02,.045,.045,.015,-.025,-.025,.035,.05]);a.plot(t,l,'o-',c=BLUE,ms=4);a.axhline(0,c=GRAY,lw=.65);panel(a,'c','Prescribed displacement');a.set(xlabel='Normalized time',ylabel='Driven displacement');grid(a);save(fig,'geometry')
def triangles():
 fig=plt.figure(figsize=(10.2,8.35));g=fig.add_gridspec(5,3,height_ratios=[1,.095,.16,1,.095],left=.035,right=.985,bottom=.12,top=.963,wspace=.085,hspace=.18)
 for i,geom in enumerate(['hole','notch']):
  a=np.load(I/f'tri_reconstructed_{geom}_linear.npz');b=np.load(I/f'tri_reconstructed_{geom}_nonlinear.npz');assert np.array_equal(a['p'],b['p']) and np.array_equal(a['e'],b['e']);k=int(np.argmax(a['load']));c=0 if i==0 else 2;s0=np.einsum('eij,ej->ei',a['B'],a['U'][k][a['ix']])[:,c];s1=np.einsum('eij,ej->ei',b['B'],b['U'][k][b['ix']])[:,c];d=s1-s0;v=max(abs(s0).max(),abs(s1).max());dv=max(abs(d).max(),1e-15);meta['tri_'+geom]={'time_index':k,'displacement':float(a['load'][k]),'signed_limits':[-float(v),float(v)],'difference_limits':[-float(dv),float(dv)],'field':'epsilon_xx' if i==0 else 'gamma_xy'}
  for j,(s,cl,title) in enumerate([(s0,(-v,v),'Linear hereditary'),(s1,(-v,v),'Nonlinear generator'),(d,(-dv,dv),'Signed difference')]):
   ax=fig.add_subplot(g[i*3,j]);ax.tripcolor(a['p'][:,0],a['p'][:,1],triangles=a['e'],facecolors=s,shading='flat',cmap='coolwarm',vmin=cl[0],vmax=cl[1],edgecolors='none',antialiased=False,rasterized=True);ax.set_aspect('equal');ax.set(xlim=(0,1),ylim=(0,1));ax.margins(0);ax.axis('off');panel(ax,'abcdef'[i*3+j],title)
  cb(fig,fig.add_subplot(g[i*3+1,:2]),'coolwarm',(-v,v),r'Tension: $\varepsilon_{xx}$' if i==0 else r'Shear: $\gamma_{xy}$');cb(fig,fig.add_subplot(g[i*3+1,2]),'coolwarm',(-dv,dv),r'$\Delta\varepsilon_{xx}$' if i==0 else r'$\Delta\gamma_{xy}$')
 fig.text(.5,.018,'Recovered constant-strain triangular fields on the reference mesh.\nFirst global maximum displacement: tension step 3; shear step 9 (of 10).',ha='center',fontsize=10.2);save(fig,'strain_fields')
LAB={'field_hole_broad80':'Hole · broad','field_hole_linear':'Hole · linear','field_hole_nonlinear':'Hole · nonlinear','field_notch_broad80':'Notch · broad','field_notch_linear':'Notch · linear','field_notch_nonlinear':'Notch · nonlinear','fixed_hole_0':'VF hole · linear','fixed_hole_300':'VF hole · nonlinear','fixed_notch_0':'VF notch · linear','fixed_notch_300':'VF notch · nonlinear','q1_hole_0':'Q1 hole · linear','q1_hole_300':'Q1 hole · nonlinear','q1_notch_0':'Q1 notch · linear','q1_notch_300':'Q1 notch · nonlinear'}
def planar_results():
 r=[v for v in json.load(open(S/'ablation.json')) if v['mode']=='joint'];fig,(a,b)=plt.subplots(1,2,figsize=(9.3,5.3),layout='constrained',gridspec_kw={'width_ratios':[1.12,1]});
 for ax,k,kind,c,tt in [(a,'a','compatible',BLUE,'Feasible upper bounds'),(b,'b','nonlinear',RED,'Separating lower bounds')]:
  data=[v for v in r if (v['kind']=='compatible')==(kind=='compatible')];i=np.arange(len(data));val=np.array([v['upper'] if kind=='compatible' else v['lower'] for v in data]);ax.scatter(val,i,marker='o' if kind=='compatible' else 's',s=54,facecolors='white' if kind=='compatible' else c,edgecolors=c,lw=1.4);ax.set(yticks=i,yticklabels=[LAB[v['name']] for v in data],xscale='log',xlabel='Verified discrepancy endpoint');ax.invert_yaxis();grid(ax,'x');panel(ax,k,tt)
  if kind=='compatible':ax.axvline(1e-7,ls='--',c=GRAY,label=r'$\varepsilon=10^{-7}$');ax.set_xlim(1e-8,1.5e-7);ax.legend(frameon=False,loc='lower left',fontsize=9)
  else:ax.set_xlim(4e-4,.02);ax.axvline(1e-7,ls='--',c=GRAY);ax.text(.98,.96,r'All $L>10^{-7}$',transform=ax.transAxes,ha='right',va='top',color=RED,fontsize=9)
 fig.suptitle(r'All 14 planar problems meet the numerical gap target $10^{-7}$',fontsize=12,weight='semibold');save(fig,'two_dim')
def frontier():
 r=pd.read_csv(I/'v3_frontier_summary.csv');names=r.name.drop_duplicates().tolist();fig,a=plt.subplots(figsize=(9,4.9));fig.subplots_adjust(left=.23,right=.97,bottom=.25,top=.96);
 for i,n in enumerate(names):
  d=r[r.name==n].sort_values('epsilon');mid=(d.lower+d.upper)/2;a.plot(mid,[i-.12,i+.12],c='#b1c2cd',lw=1.6)
  for j,(v,c,m) in enumerate(zip(d.itertuples(),[BLUE,RED],['o','s'])):a.errorbar((v.lower+v.upper)/2,i+(j-.5)*.24,xerr=(v.upper-v.lower)/2,fmt=m,color=c,ms=6,capsize=4,lw=1.4)
 a.axvline(.9,c=GRAY,ls='--',label='90% of reference caps');a.set(yticks=np.arange(len(names)),yticklabels=[LAB[n] for n in names],xlabel='Certified minimum common stiffness scale',xlim=(.75,1.01));a.invert_yaxis();grid(a,'x');a.legend(handles=[Line2D([0],[0],marker='o',c=BLUE,ls='',label=r'$\varepsilon=10^{-5}$'),Line2D([0],[0],marker='s',c=RED,ls='',label=r'$\varepsilon=10^{-3}$'),Line2D([0],[0],c=GRAY,ls='--',label='90% of reference caps')],loc='upper center',bbox_to_anchor=(.5,-.17),ncol=3,frameon=False,fontsize=9);save(fig,'frontier')
def cluster():
 r=[v for v in json.load(open(S/'cluster_refit.json')) if v['kind']=='compatible'];fig,a=plt.subplots(figsize=(9,4.9));fig.subplots_adjust(left=.23,right=.97,bottom=.27,top=.96);i=np.arange(len(r));l=np.array([v['lower'] for v in r]);u=np.array([v['all_rate_upper'] for v in r]);a.hlines(i,u,l,colors='#a7bac6',lw=1.6);a.scatter(u,i,s=55,fc='white',ec=BLUE,lw=1.5,label='Physical all-rate class: upper bound');a.scatter(l,i,s=50,c=RED,marker='s',label='Selected compact grid: lower bound');a.axvline(1e-7,ls='--',c=GRAY,label=r'Decision tolerance $10^{-7}$');a.set(yticks=i,yticklabels=[LAB[v['name']] for v in r],xscale='log',xlabel='Verified discrepancy endpoint');a.invert_yaxis();a.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.16),ncol=2,fontsize=9);grid(a,'x');save(fig,'cluster')
def uncertainty():
 r=pd.read_csv(T/'uncertainty_summary.csv');r=r[r.name.str.endswith('1200')];names=['hex_4_0_1200','hex_4_1_1200','hex_8_0_1200','hex_8_1_1200'];labs=['64 tension','64 shear','512 tension','512 shear'];cs=[BLUE,RED,GREEN,PURPLE];fig,(a,b)=plt.subplots(1,2,figsize=(9.4,4.1),layout='constrained');x=r.rho.drop_duplicates().sort_values().to_numpy();
 for n,l,c in zip(names,labs,cs):
  d=r[r.name==n].sort_values('rho');v=d.coupled_lower.to_numpy();a.plot(d.rho,np.ma.masked_where(v<=0,v),'o-',c=c,label=l,ms=4.5);a.scatter(d.rho[v<=0],np.repeat(1e-7,(v<=0).sum()),marker='v',facecolors='none',edgecolors=c,s=35)
 a.set(yscale='log',xlabel=r'Uncertainty radius $\rho$',ylabel='Coupled lower bound',ylim=(6e-8,.002));a.axhline(1e-5,ls='--',c=GRAY);a.legend(frameon=False,fontsize=9);panel(a,'a','Certified lower bounds');grid(a);a.text(.97,.03,'Open triangles: zero bound\n(display floor only)',transform=a.transAxes,ha='right',fontsize=8.5,color=GRAY)
 for key,col,lab,m in [('coupled_decision',BLUE,'Shared affine','o'),('independent_decision',RED,'Independent allowances','s')]:
  vals=[sum((r.rho==z)&(r[key]=='incompatible')) for z in x];b.plot(x,vals,marker=m,c=col,ls='-',label=f'{lab} ({sum(vals)}/32)')
 b.set(xlabel=r'Uncertainty radius $\rho$',ylabel='Certified rejections (of four)',yticks=range(5),ylim=(-.15,4.4));panel(b,'b','Decision retention');grid(b);b.legend(frameon=False,fontsize=9);save(fig,'uncertainty')
def dic():
 z=zipfile.ZipFile(I/'DIC_raw.zip');names=sorted([n for n in z.namelist() if '_fields_' in n],key=lambda n:float(n.split('_fields_')[1].split(' ')[0]));frames=[pd.read_csv(z.open(n),skiprows=5).set_index('id') for n in names];ids=frames[0].index
 for d in frames[1:]:ids=ids.intersection(d.index)
 ids=ids.sort_values();assert len(ids)==3870;ref=frames[0].loc[ids,['x','y','z']].to_numpy();ks=[4,12,35];vv=[frames[k].loc[ids].epsilon_y.to_numpy() for k in ks];vmin=min(v.min() for v in vv);vmax=max(v.max() for v in vv);sync=pd.read_csv(N/'synchronization.csv').set_index('stack_frame');meta['DIC']={'frames':ks,'color_limits_pct':[float(vmin),float(vmax)],'common_points':len(ids),'plot':'measured reference positions, point display only; no interpolation'}
 fig,axes=plt.subplots(1,3,figsize=(8.8,6.1),layout='constrained');
 for i,(ax,k,v) in enumerate(zip(axes,ks,vv)):
  sc=ax.scatter(ref[:,0],ref[:,1],c=v,s=6.0,cmap='turbo',vmin=vmin,vmax=vmax,linewidths=0,marker='s',rasterized=True);ax.set_aspect('equal');ax.set(xlabel='Reference X (mm)',xlim=(ref[:,0].min()-.2,ref[:,0].max()+.2),ylim=(ref[:,1].min()-.2,ref[:,1].max()+.2));panel(ax,'abc'[i],f'Frame {k}\n$t={sync.loc[k,"trigger_time"]:.2f}$ s');ax.tick_params(labelsize=9)
 axes[0].set_ylabel('Reference Y (mm)');fig.colorbar(sc,ax=axes,shrink=.85,pad=.025,label='Exported axial strain (%)');save(fig,'nist_fields_replay')
if __name__=='__main__':
 for fn in [conceptual,planar_geometry,triangles,planar_results,frontier,cluster,uncertainty,dic]:fn();print(fn.__name__,flush=True)
 (P/'rendering_parameters_2d.json').write_text(json.dumps(meta,indent=2))
