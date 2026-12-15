import json,csv,collections,hashlib
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent
read=lambda n:json.loads((P/(n+'.json')).read_text())
def write(name,data):
 with (P/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
hexs=read('hex_results');retry={x['name']:x for x in read('retry')};out=[]
for x in hexs:
 r=retry.get(x['name'],x)['result'];a=retry.get(x['name'],x)['audit'];out.append(dict(name=x['name'],elements=x['elements'],dofs=x['dofs'],rows=x['rows'],lower=r['lower'],upper=r['upper'],gap=r['gap'],master_rows=r['rows'],status=r['status'],initial_status=x['result']['status'],decision='compatible' if r['upper']<=1e-5 else 'incompatible' if r['lower']>1e-5 else 'unresolved',eq_error=x['eq_error'],assembly_error=x['assembly_error'],audit_primal=a['original_primal_bound_reproduced'],audit_dual=a['original_dual_bound_reproduced']))
write('hex_summary',out);d=read('diagnostic_results');write('diagnostic_summary',[{k:v for k,v in x.items() if k!='result'}|{'decision':'compatible' if x['upper']<=1e-5 else 'incompatible' if x['lower']>1e-5 else 'unresolved'} for x in d]);m=read('certificate_maps');write('certificate_weight_summary',[{k:v for k,v in x.items() if k!='temporal_weight'} for x in m]);u=read('uncertainty_results');write('uncertainty_summary',[{k:v for k,v in x.items() if k!='vertex_bounds_exact'} for x in u]);rec=read('recovery_results');write('recovery_summary',[dict(name=x['name'],rho=x['rho'],nuisance=x['nuisance'],upper=x['result']['upper'],decision=x['decision']) for x in rec]);
fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained');styles=['o-','s--','^-','d--'];cases=['hex_4_0_1200','hex_4_1_1200','hex_8_0_1200','hex_8_1_1200'];labels=['64 elem. tension','64 elem. shear','512 elem. tension','512 elem. shear'];
for name,lab,st in zip(cases,labels,styles):
 x=[v for v in u if v['name']==name];axes[0].plot([v['rho'] for v in x],[v['coupled_lower']*1e6 for v in x],st,label=lab,ms=4)
axes[0].axhline(10,ls=':',c='0.3',label='Decision tolerance');axes[0].set(xlabel='Uncertainty radius',ylabel='Verified lower bound × $10^6$',title='Nonlinear controls');axes[0].legend(fontsize=8);axes[0].set_yscale('symlog',linthresh=10)
rr=[0,.25,.5,.8,1,2,4,8];a=[sum(v['coupled_decision']=='incompatible' for v in u if v['rho']==r and v['name'].endswith('1200')) for r in rr];b=[sum(v['independent_decision']=='incompatible' for v in u if v['rho']==r and v['name'].endswith('1200')) for r in rr];axes[1].plot(rr,a,'o-',label='Shared affine');axes[1].plot(rr,b,'s--',label='Independent box');axes[1].set(xlabel='Uncertainty radius',ylabel='Certified nonlinear rejections (of 4)',ylim=(-.2,4.2),yticks=np.arange(5),title='Effect of preserving correlations');axes[1].legend();fig.savefig(P/'uncertainty_results.png',dpi=200);plt.close(fig)
audit=read('diagnostic_audit');ver=dict(hex_final_certified=sum(x['status']=='certified' for x in out),hex_final_decisions=collections.Counter(x['decision'] for x in out),hex_audit_passes=sum(x['audit_primal'] and x['audit_dual'] for x in out),diagnostic_runs=len(d),diagnostic_gap_passes=sum(x['status']=='certified' for x in d),diagnostic_audit_passes=sum(x['original_primal_bound_reproduced'] and x['original_dual_bound_reproduced'] for x in audit),uncertainty_runs=len(u),nonlinear_coupled_rejections=sum(x['name'].endswith('1200') and x['coupled_decision']=='incompatible' for x in u),nonlinear_independent_rejections=sum(x['name'].endswith('1200') and x['independent_decision']=='incompatible' for x in u),recovered=sum(x['decision']=='compatible' for x in rec));(P/'verification_summary.json').write_text(json.dumps(ver,indent=2));print(ver)
(P/'dataset_sha256.json').write_text(json.dumps({x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in P.glob('*.npz')},indent=2))
