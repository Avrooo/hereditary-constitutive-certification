import pathlib,json,zipfile,bisect
from fractions import Fraction as F
import pandas as pd
P=pathlib.Path(__file__).resolve().parent
cs=json.loads((P/'elastomer_certificates.json').read_text());z=zipfile.ZipFile(P.parent/'Stress relaxation.zip');a=pd.read_csv(P/'elastomer_replay.csv').merge(pd.read_csv(P/'v2_reference_bounds.csv'),on='material',validate='one_to_one');a['difference_pp']=a.nominal_pct-a.old_nominal_pct;out=[]
for j,c in enumerate(cs):
    d=pd.read_csv(z.open(c['filename']),dtype=str,nrows=12000); t=[F(x) for x in d['Time (s)']];e=[F(x)/100 for x in d['Strain (%)']];s=[F(x) for x in d['Stress (MPa)']];w={int(k):F(v) for k,v in c['weights'].items()};assert sum(w.values())==0 and sum(abs(x) for x in w.values())==1
    refdata=sorted(s[i] for i,x in enumerate(t) if 9<=x<=11);m=len(refdata);ref=(refdata[(m-1)//2]+refdata[m//2])/2;assert ref==F(c['reference'])
    # Independent direct interpolation at every piecewise-linear lag breakpoint.
    knots=sorted({t[i]-t[k] for i in w for k in range(i+1)});h=F(0)
    for r in knots:
        v=F(0)
        for i,wi in w.items():
            x=t[i]-r
            if x<=t[0]:ex=e[0]
            else:
                k=bisect.bisect_right(t,x,0,i+1)-1
                ex=e[k] if x==t[k] else e[k]+(e[k+1]-e[k])*(x-t[k])/(t[k+1]-t[k])
            v+=wi*(e[i]-ex)
        h=max(h,v)
    wy=sum(wi*s[i]/ref for i,wi in w.items());L=max(F(0),wy-20*h);assert h==F(c['support_upper']) and wy==F(c['dual_data']) and L==F(c['lower'])
    # Extend slope interval to include the full positive timing allowance.
    last=bisect.bisect_left(t,t[max(w)]+F(1,1000));vmax=max(abs((e[k]-e[k-1])/(t[k]-t[k-1])) for k in range(1,last+1));combined=max(F(0),L-F(5,100));timing=max(F(0),combined-40*vmax*F(1,1000));a.loc[j,'timing_1ms_pct']=float(100*timing);a.loc[j,'prefix_max_strain_rate']=float(vmax)
    out.append(dict(material=c['material'],exact_replay=True,breakpoints=len(knots),extended_prefix_slope=str(vmax),timing_lower=str(timing)))
    print(c['material'], 'PASS',float(timing*100),flush=True)
a.to_csv(P/'comparison_to_V2.csv',index=False);a[[k for k in a.columns if k not in ['old_nominal_pct','difference_pp']]].to_csv(P/'elastomer_replay.csv',index=False);(P/'independent_verification.json').write_text(json.dumps(out,indent=2))
