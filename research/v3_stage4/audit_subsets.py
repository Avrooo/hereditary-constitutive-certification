from pathlib import Path
import sys,json,numpy as np
P=Path(__file__).parent;sys.path.insert(0,str(P.parent/'v3_stage3'))
from audit import audit
out=[]
for x in json.loads((P/'diagnostic_results.json').read_text()):
 z=np.load(P/(x['name']+'.npz'));p,e,free,inc=z['p'],z['e'],z['free'],z['incl'];nr=len(free)+1;y=z['y'];rows=np.arange(len(y));k=rows//nr;sp=rows%nr;force=sp==nr-1;near=np.isin(free//3,np.unique(e[inc]));near_rows=np.r_[near,False][sp];hold=np.isclose(np.diff(z['load']),0);masks={'reaction_only':force,'nodal_only':~force,'near_plus_reaction':near_rows|force,'far_plus_reaction':~near_rows,'first_8':k<8,'last_4':k>=8,'hold_only':hold[k],'ramp_only':~hold[k]};mask=masks[x['subset']];a=audit(z['A'][mask],y[mask],x['result']);out.append(dict(name=x['name'],subset=x['subset'],**a));(P/'diagnostic_audit.json').write_text(json.dumps(out,indent=2));print(x['name'],x['subset'],a['original_primal_bound_reproduced'],a['original_dual_bound_reproduced'],flush=True)
