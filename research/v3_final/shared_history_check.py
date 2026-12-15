"""Exact nonuniform finite-ramp shared-spectrum protocol check (synthetic only).
Times are integer multiples of a base interval. For transformed mass nu=g(q)mu,
g(q**d)/g(q)=(1+q+...+q**(d-1))/d, including q=1.
A separate unknown constant stress offset is allowed for each record.
"""
from fractions import Fraction as F
from pathlib import Path
import json,sys
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent/'v3_stage3'))
from solver import f_bounds

def generator(t,e,q):
 x=F(0);out=[x]
 for i in range(1,len(t)):
  d=t[i]-t[i-1];x=q**d*x+sum(q**k for k in range(d))/d*(e[i]-e[i-1]);out.append(x)
 return out

def forward(t,e,atoms,offset):
 g=[generator(t,e,q) for q,v in atoms];return [offset+sum(v*z[i] for (_,v),z in zip(atoms,g)) for i in range(len(t))]

t=[0,1,3,4,7,8];e=list(map(F,['0','1/50','1/50','-1/100','-1/100','3/100']));e2=[2*x for x in e];a=[(F(1,2),F(3,4)),(F(1),F(1,4))];b=[(q,F(3,2)*v) for q,v in a];W=F(3);eps=F(1,10000)
y1=forward(t,e,a,F(1,200));y2=forward(t,e2,a,F(-1,100));y3=forward(t,e2,b,F(-1,100))
assert all(sum(v*f_bounds(q)[1] for q,v in at)<=W for at in (a,b))
# y2(t)-y2(0)-2*(y1(t)-y1(0)) annihilates every shared hereditary spectrum, including signed ones.
def lower(y):return max(abs(y[i]-y[0]-2*(y1[i]-y1[0]))/6 for i in range(1,len(t)))
assert lower(y2)==0 and lower(y3)>eps
out={'description':'Constructed nonuniform finite-ramp records, not experiments','base_times':t,'first_strain':[str(x) for x in e],'second_strain':[str(x) for x in e2],'first_stress':[str(x) for x in y1],'second_stress_shared':[str(x) for x in y2],'second_stress_different':[str(x) for x in y3],'cap':str(W),'epsilon':str(eps),'shared_positive_witness_residual':'0','separate_positive_witness_residual':'0','different_spectra_shared_architecture_lower_exact':str(lower(y3)),'different_spectra_shared_architecture_lower':float(lower(y3)),'shared_compatible':True,'different_spectra_separately_compatible_but_jointly_incompatible':True}
(P/'shared_history_check.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
