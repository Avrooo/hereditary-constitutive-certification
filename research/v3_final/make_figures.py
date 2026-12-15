from pathlib import Path
import csv,json,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;R=P.parent;F=P/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160,'savefig.bbox':'tight','axes.labelsize':9,'legend.fontsize':8})
blue='#235d88';red='#a94b37';gray='#747474'
def save(fig,name):fig.savefig(F/(name+'.pdf'));plt.close(fig)
def read(f):return list(csv.DictReader((R/f).open()))
# Four-level schematic with explicit decisions.
fig,ax=plt.subplots(figsize=(7.2,2.65));ax.set_axis_off();
for i,(t,s) in enumerate([('Signed architecture','Architecture'),('Positive spectra','Positivity'),('Physical stiffness','Stiffness cap'),('Finite rate grid','Spectral grid')]):
 x=.025+i*.247
 ax.add_patch(plt.Rectangle((x,.45),.225,.34,facecolor='#edf2f6',edgecolor=blue,transform=ax.transAxes));ax.text(x+.1125,.62,t,ha='center',va='center',transform=ax.transAxes,weight='bold',fontsize=9);ax.text(x+.1125,.27,s+' failure',ha='center',va='center',transform=ax.transAxes,fontsize=8,color=red);ax.annotate('',xy=(x+.1125,.34),xytext=(x+.1125,.45),xycoords=ax.transAxes,arrowprops=dict(arrowstyle='->',color=red));
 if i<3:ax.annotate('',xy=(x+.246,.62),xytext=(x+.225,.62),xycoords=ax.transAxes,arrowprops=dict(arrowstyle='->',color=blue))
ax.text(.5,.94,'Nested admissible response sets: witness for the larger class, separator for the smaller class',ha='center',va='center',transform=ax.transAxes,fontsize=9);ax.text(.5,.06,'Insufficient evidence: unresolved.  Passing the final test establishes sampled-data compatibility only.',ha='center',transform=ax.transAxes,fontsize=8);save(fig,'hierarchy')
# 2D certificate bounds and clustered grid lower bounds for matched compatible cases
r=json.loads((R/'v3_stage3/ablation.json').read_text());r=[x for x in r if x['mode']=='joint'];labels={'field_hole_broad80':'H broad','field_hole_linear':'H linear','field_hole_nonlinear':'H nonlinear','field_notch_broad80':'N broad','field_notch_linear':'N linear','field_notch_nonlinear':'N nonlinear','fixed_hole_0':'VF H linear','fixed_hole_300':'VF H nonlinear','fixed_notch_0':'VF N linear','fixed_notch_300':'VF N nonlinear','q1_hole_0':'Q1 H linear','q1_hole_300':'Q1 H nonlinear','q1_notch_0':'Q1 N linear','q1_notch_300':'Q1 N nonlinear'}
fig,ax=plt.subplots(figsize=(6.8,3.6));
for i,x in enumerate(r):
 comp=x['kind']=='compatible';ax.scatter(x['upper'] if comp else x['lower'],i,marker='o' if comp else '^',color=blue if comp else red,s=25)
ax.set_yticks(range(len(r)),[labels.get(x['name'],x['name']) for x in r]);ax.invert_yaxis();ax.set_xscale('log');ax.axvline(1e-7,color=gray,ls='--',lw=1);ax.set_xlabel('Verified discrepancy endpoint');ax.scatter([],[],color=blue,label='Compatible: upper');ax.scatter([],[],color=red,marker='^',label='Incompatible: lower');ax.legend(loc='lower center',bbox_to_anchor=(.5,-.35),ncol=2);save(fig,'two_dim')
# frontier
r=read('v3_stage2/v3_frontier_summary.csv');cases=list(dict.fromkeys(x['name'] for x in r));fig,ax=plt.subplots(figsize=(7,3.6));
for k,e in enumerate([1e-5,1e-3]):
 a=[next(x for x in r if x['name']==n and float(x['epsilon'])==e) for n in cases];lo=np.array([float(x['lower']) for x in a]);hi=np.array([float(x['upper']) for x in a]);ax.errorbar((lo+hi)/2,np.arange(len(cases))+(k-.5)*.24,xerr=(hi-lo)/2,fmt='o',color=[blue,red][k],label=f'$\\epsilon={e:g}$',capsize=3)
ax.set_yticks(range(len(cases)),[labels.get(n,n) for n in cases]);ax.invert_yaxis();ax.set_xlabel('Minimum common stiffness scale');ax.axvline(.9,color=gray,ls='--',lw=.9);ax.legend();save(fig,'frontier')
# ablation + sparse grid
r=json.loads((R/'v3_stage3/cluster_refit.json').read_text());r=[x for x in r if x['kind']=='compatible'];fig,ax=plt.subplots(figsize=(6.6,3.4));i=np.arange(len(r));ax.scatter([x['lower'] for x in r],i,color=red,label='Selected grid: lower bound');ax.scatter([x['all_rate_upper'] for x in r],i,color=blue,label='All-rate class: upper bound');ax.set_yticks(i,[labels.get(x['name'],x['name']) for x in r]);ax.invert_yaxis();ax.axvline(1e-7,ls='--',color=gray);ax.set_xscale('log');ax.set_xlabel('Verified discrepancy endpoint');ax.legend(loc='lower center',bbox_to_anchor=(.5,-.34),ncol=2);save(fig,'cluster')
# scale
r=read('v3_stage3/scalability_summary.csv');r=[x for x in r if x['status']=='certified'];fig,ax=plt.subplots(figsize=(6.5,3.3));
for gam,c,l in [('0',blue,'Compatible'),('300',red,'Nonlinear')]:
 a=[x for x in r if x['gamma']==gam];a.sort(key=lambda x:int(x['observations']));ax.plot([int(x['observations']) for x in a],[int(x['master_rows']) for x in a],'o-',color=c,label=l)
ax.set_xscale('log');ax.set_xlabel('Full mechanical equations');ax.set_ylabel('Final master equations');ax.legend();save(fig,'scaling')
# experimental data secondary bounds
r=list(csv.DictReader((P/'experimental_cap_sensitivity.csv').open()));fig,ax=plt.subplots(figsize=(6.8,3.8));i=np.arange(len(r));
for k,key,c,lab in [(0,'nominal_pct',blue,'Nominal'),(1,'stress_strain_memory_pct','#64858b','Stress, strain, memory'),(2,'plus_1ms_pct',red,'+ 1 ms timing')]:ax.scatter([float(x[key]) for x in r],i+(k-1)*.20,color=c,label=lab,s=19)
ax.set_yticks(i,[x['material'] for x in r]);ax.invert_yaxis();ax.axvline(1,ls='--',color=gray);ax.set_xlabel('Reported lower bound (% of reference stress)');ax.legend(loc='lower center',bbox_to_anchor=(.5,-.32),ncol=3);save(fig,'experimental')
shutil.copy2(R/'v3_stage4/hex_8_0_1200_certificate.png',F/'spatial.png');shutil.copy2(R/'v3_stage4/uncertainty_results.png',F/'uncertainty.png')
