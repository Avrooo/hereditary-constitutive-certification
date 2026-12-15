from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict
import json,numpy as np
P=Path(__file__).resolve().parent
z=np.load(P/'interior_arrays.npz'); coef=z['coefficients']; ticks=z['ticks']; w=z['weights']; norm=sum(abs(int(a)) for a in w); S=10**12
out=[]
for j in range(2):
 events=defaultdict(F)
 for a in np.flatnonzero(w):
  k,v=divmod(int(a),10)
  for l in range(k):
   left=int(ticks[k]-ticks[l+1]);right=int(ticks[k]-ticks[l]);s=F(int(w[a])*int(coef[j,k,v,l]),norm*S*(right-left));events[left]+=s;events[right]-=s
 acc=F(0); slope=F(0); prev=0; minimum=F(0)
 for b in sorted(events):
  acc+=slope*(b-prev);minimum=min(minimum,acc);slope+=events[b];prev=b
 assert slope==0
 out.append({'minimum':str(minimum),'equilibrium':str(acc),'minimum_float':float(minimum),'equilibrium_float':float(acc),'event_breakpoints':len(events)})
r=json.loads((P/'interior_results.json').read_text());assert [v['minimum'] for v in out]==r['min_cumulative_exact'];assert [v['equilibrium'] for v in out]==r['equilibrium_exact'];(P/'independent_interior_replay.json').write_text(json.dumps(out,indent=2));print(out)
