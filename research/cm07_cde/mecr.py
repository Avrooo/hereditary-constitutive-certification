"""Full scalar two-Maxwell-branch MECR (energy+dissipation+data, joint fields).
Specialization of Bonnet et al. transient variational formulation, not 2D reproduction.
"""
from pathlib import Path
import sys,csv,json,time
import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import least_squares
P=Path(__file__).resolve().parent;B=P.parent/'cm07_b';sys.path.insert(0,str(B))
from base import projected,weights,targets,F,W,solve

def parameters(x):
 a=np.exp(np.r_[x[:3],0]-max(0,*x[:3]));e=4*a[:3]/a.sum();r=np.exp(x[3:]);return e,r

def system(x,y,p,kappa):
 # e strain; internal strains a1,a2; thermodynamic tensions A1,A2 at every time node.
 e,r=parameters(x);h=1/len(p);n=len(p);eta=e[1:]/r
 M=np.zeros((6*n,5*n));b=np.zeros(6*n)
 for k in range(n):
  idx=5*k;j=6*k
  # 2*ECR energy gap: [sigma-sum A-E0*strain]^2/E0 + branch gaps
  M[j,idx]=-np.sqrt(e[0]);M[j,idx+3:idx+5]=-1/np.sqrt(e[0]);b[j]=-y[k]/np.sqrt(e[0])
  for l in range(2):
   M[j+1+l,idx]=-np.sqrt(e[l+1]);M[j+1+l,idx+1+l]=np.sqrt(e[l+1]);M[j+1+l,idx+3+l]=1/np.sqrt(e[l+1])
   M[j+3+l,idx+3+l]=1/np.sqrt(eta[l]);M[j+3+l,idx+1+l]=-np.sqrt(eta[l])/h
   if k:M[j+3+l,idx-5+1+l]=np.sqrt(eta[l])/h
  M[j+5,idx]=np.sqrt(kappa);b[j+5]=np.sqrt(kappa)*p[k]
 return M*np.sqrt(h),b*np.sqrt(h)

def fit(p,y,kappa):
 # same material parameters across both projected histories, independent corrected histories
 def evaluate(x,full=False):
  rr=[];fields=[];normal=[]
  for i in range(p.shape[1]):
   M,b=system(x,y[:,i],p[:,i],kappa);u=lstsq(M,b,lapack_driver='gelsy')[0];res=M@u-b;rr.append(res);fields.append(u.reshape(-1,5));normal.append(float(np.max(abs(M.T@res))))
  return (np.concatenate(rr),np.stack(fields,axis=1),max(normal)) if full else np.concatenate(rr)
 start=np.array([0.,0.,0.,np.log(.5),np.log(3.)]);t=time.perf_counter();fit=least_squares(evaluate,start,bounds=([-8]*3+[-5]*2,[8]*3+[5]*2),max_nfev=120,ftol=1e-10,xtol=1e-10,gtol=1e-9);rr,u,norm=evaluate(fit.x,True);e,r=parameters(fit.x);res=rr.reshape(p.shape[1],len(p),6);parts=np.sum(res**2,axis=(0,1))/2
 return dict(mecr_total=float(parts.sum()),stored_energy_gap=float(parts[:3].sum()),dissipation_gap=float(parts[3:5].sum()),data_penalty=float(parts[5]),max_kinematic_correction=float(np.max(abs(u[:,:,0]-p))),fixed_parameter_stationarity=norm,params_masses=e.tolist(),params_rates=r.tolist(),nfev=fit.nfev,outer_status=fit.status,seconds=time.perf_counter()-t),u

def run():
 rows=[]
 for gamma in (0,20):
  for n,nt in ((8,8),(16,16),(32,32)):
   z=np.load(B/f'fe_{n}_{nt}_{gamma}.npz');proj=projected(z['U'],weights(n));p=np.array(proj[1:],float);yb=[v for k in range(1,nt+1) for v in targets(F(k,nt),gamma)];y=np.array([(a+b)/2 for a,b in yb],float).reshape(nt,2);aa=np.array([[proj[k-s][i]-proj[k-s-1][i] if s<k else F(0) for s in range(nt)] for k in range(1,nt+1) for i in range(2)],float)
   cert=solve(aa,y.ravel(),[4.],tol=1e-7,maxiter=100,mode='full',time_limit=8);print('cert',n,nt,gamma,cert['lower'],cert['upper'],flush=True)
   (P/f'mecr_cert_{n}_{nt}_{gamma}.json').write_text(json.dumps(cert,indent=2))
   for kappa in (1.,100.,10000.):
    f,u=fit(p,y,kappa);row=dict(n=n,nt=nt,gamma=gamma,kappa=kappa,cert_lower=cert['lower'],cert_upper=cert['upper'],cert_gap=cert['gap'],**f);rows.append(row);np.savez_compressed(P/f'mecr_fields_{n}_{nt}_{gamma}_{int(kappa)}.npz',fields=u,p=p,y=y);print(row,flush=True)
    with open(P/'mecr_results.csv','w') as out:w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':run()
