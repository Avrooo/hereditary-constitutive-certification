from production import solve
from pathlib import Path
import numpy as np,json,sys,time
from fractions import Fraction as F
P=Path(__file__).parent
sys.path.insert(0,str(P.parent/'cm04_2'));from screen import signed_screen

def workflow(A,y,M,threshold=1e-5):
 t=time.perf_counter();r,c=A.shape;rho=(F(1,2*10**10)+F(1,10**12))*(1+sum(M)*(c//len(M)))
 # A cheap signed architecture certificate on selected rows is valid for the full rounded model.
 # Transfer to original arrays ONLY for bounded positive spectra; signed moments have no norm cap.
 ix=np.argsort(np.linalg.norm(A,axis=1)+abs(y))[-min(r,2*c+8):];s=signed_screen(A[ix],y[ix]);l=F(s.get('lower_exact','0'))
 if l-rho>F(str(threshold)):
  return dict(status='rejected_bounded_class',stage='signed_architecture',lower=float(l-rho),signed_rounded_lower=float(l),seconds=time.perf_counter()-t)
 a=solve(A,y,M=M,eps=threshold);retry=False
 if a['status'] in ('unresolved_master','unresolved_spectral_precision','iteration_limit','master_failure'):
  retry=True;b=solve(A,y,M=M,eps=threshold,precision=13,maxiter=150,root_acceleration=False)
  if b['gap']<a['gap']:a=b
 if a['raw_lower']>threshold:status='rejected_bounded_class'
 elif a['raw_upper']<=threshold:status='compatible_bounded_class'
 else:status='unresolved'
 return dict(status=status,stage='positive_spectrum',retry=retry,lower=a['raw_lower'],upper=a['raw_upper'],seconds=time.perf_counter()-t,detail=a)

if __name__=='__main__':
 out=[]
 for f in sorted((P.parent/'cm04_2'/'data').glob('*.npz')):
  z=np.load(f);M=(5,5,5) if f.stem.startswith('q1') else (5,5);a=workflow(z['A'],z['y'],M);a['name']=f.stem;out.append(a);print(f.stem,a['status'],a['stage'],a['seconds'],flush=True)
 (P/'workflow.json').write_text(json.dumps(out,indent=2))
