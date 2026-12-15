"""Secondary sensitivity analysis of rounded values in V2 Table 6, NOT a raw-data replay.
At W0=20 and tolerance 1% of reference stress, use a conservative lower bound from
rounded percentages (subtract 0.005 percentage points). For W>=W0, a nominal
certificate loses at most R*(W-W0), with R an assumed upper bound on strain range.
With fixed bounded strain error de, loss increases by 2*de*(W-W0).
The 0.35 strain range is an illustrative scenario, not instrument-certified.
"""
from fractions import Fraction as F
from pathlib import Path
import csv
P=Path(__file__).resolve().parent
raw=[('Cheetah','7.61','2.61','0'),('Dragon Skin 20','28.55','23.55','19.76'),('Dragon Skin 30','28.34','23.34','19.70'),('Ecoflex 00-20','31.76','26.76','23.38'),('Ecoflex 00-30','32.40','27.40','23.32'),('Ecoflex 00-50','27.76','22.76','19.71'),('Filaflex 60A','5.44','0.44','0'),('FsCO-BMI689','29.60','24.60','20.70'),('Mold Max 14NV','28.96','23.96','19.84'),('Mold Star 30','29.96','24.96','20.98')]
W0=F(20);eps=F(1,100);R=F(35,100);de=F(5,10000)
rows=[]
for name,*s in raw:
 b=[max(F(0),(F(x)-F(5,1000))/100) for x in s]
 low=[None if z<=eps else W0+(z-eps)/k for z,k in zip(b[:2],[R,R+2*de])]
 rows.append(dict(material=name,nominal_pct=s[0],stress_strain_memory_pct=s[1],plus_1ms_pct=s[2],nominal_excludes_W20=b[0]>eps,combined_excludes_W20=b[1]>eps,timing_excludes_W20=b[2]>eps,nominal_conditional_Wmin_lower='' if low[0] is None else float(low[0]),combined_conditional_Wmin_lower='' if low[1] is None else float(low[1])))
with (P/'experimental_cap_sensitivity.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for k in ['nominal_excludes_W20','combined_excludes_W20','timing_excludes_W20']:print(k,sum(r[k] for r in rows))
print('nominal Wmin lower range',min(r['nominal_conditional_Wmin_lower'] for r in rows),max(r['nominal_conditional_Wmin_lower'] for r in rows))
print('combined Wmin lower range',min(r['combined_conditional_Wmin_lower'] for r in rows if r['combined_conditional_Wmin_lower']!=''),max(r['combined_conditional_Wmin_lower'] for r in rows if r['combined_conditional_Wmin_lower']!=''))
