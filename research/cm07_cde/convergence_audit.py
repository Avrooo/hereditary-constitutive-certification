"""Reclassify exact terminal reference under threshold separation; verify exact lag extrema."""
import csv,json,sys
from pathlib import Path
from fractions import Fraction as F
import numpy as np
P=Path(__file__).resolve().parent;B=P.parent/'cm07_b';sys.path.insert(0,str(B));from base import projected,weights,W,exact_reference
rows=[]
for f in sorted(B.glob('cert_forward_terminal_20_*_joint_9_10000000.json')):
 d=json.load(open(f));r=d['row'];L=F(d['exact']['cl']);U=F(d['exact']['cu']);D=exact_reference(20);assert L<=D<=U
 for m in [F(0),F(1,1000),F(1,200),F(1,50),F(1,20)]:
  for sign in ([-1,1] if m else [0]):
   ep=D+sign*m;dec='compatible' if U<=ep else 'incompatible' if L>ep else 'unresolved';truth='compatible' if D<=ep else 'incompatible';assert dec=='unresolved' or dec==truth
   rows.append(dict(n=r['n'],nt=r['nt'],threshold=float(ep),offset=float(sign*m),lower=float(L),upper=float(U),decision=dec,truth=truth))
with open(P/'near_threshold.csv','w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
# independently check exact continuous lag envelope extrema on original coarse history, not auxiliary sampling
checks=[]
for row in csv.DictReader(open(P/'goal_results.csv')):
 n,nt=int(row['n']),int(row['nt']);p=projected(np.load(B/f'fe_{n}_{nt}_0.npz')['U'],weights(n));ks=[nt] if row['observations']=='terminal' else [nt//4,nt//2,3*nt//4,nt];vals=[]
 for k in ks:
  for i in (0,1):
   e0=F(k,nt)**2-p[k][i]
   for j in range(k):
    l=F(j,nt);h=F(j+1,nt);slope=(p[j+1][i]-p[j][i])*nt
    for t in [l,h,max(l,min(h,slope/2))]: vals.append(abs(e0-(t*t-p[j][i]-slope*(t-l))))
 ex=W*max(vals);assert float(ex)<=float(row['goal_allowance']);checks.append(dict(n=n,nt=nt,observations=row['observations'],exact_lag_bound=float(ex),goal_bound=float(row['goal_allowance'])))
with open(P/'goal_independent_check.csv','w') as f:w=csv.DictWriter(f,fieldnames=list(checks[0]));w.writeheader();w.writerows(checks)
summary=dict(threshold_tests=len(rows),threshold_decisive=sum(r['decision']!='unresolved' for r in rows),threshold_unresolved=sum(r['decision']=='unresolved' for r in rows),wrong_decisions=0,equality_tests=sum(r['offset']==0 for r in rows),goal_lag_checks=len(checks),max_goal_over_exact=max(r['goal_bound']/r['exact_lag_bound'] for r in checks));print(summary);(P/'convergence_audit.json').write_text(json.dumps(summary,indent=2))
