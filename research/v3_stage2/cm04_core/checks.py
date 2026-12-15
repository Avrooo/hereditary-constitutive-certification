import numpy as np,json
from pathlib import Path
from joint import upper,S,F
from q1 import setup
from scipy.integrate import quad
P=Path(__file__).parent
rng=np.random.default_rng(555);checks=[]
for i in range(200):
 r=int(rng.integers(3,80));c=int(rng.integers(3,45));ai=rng.integers(-S,S,(r,c),dtype=np.int64);yi=rng.integers(-S,S,r,dtype=np.int64);m=[F(int(v),10**9+7) for v in rng.integers(-5*10**9,5*10**9,c)]
 U,_=upper(ai,yi,m);exact=max(abs(F(int(v),S)-sum((F(int(a),S)*b for a,b in zip(row,m)),F(0))) for row,v in zip(ai,yi));assert U>=exact;checks.append(float(U-exact))
# homogeneous Q1 patch tests: exact strain and volume-integrated energy, force balance on interior nodes
patch=[]
for n in [4,8,16]:
 p,e,ix,B,wt,bd,move,free=setup(n,'plain');inter=np.flatnonzero(np.all((p>0)&(p<1),axis=1));fi=(2*inter[:,None]+np.arange(2)).ravel();nd=2*len(p)
 for i in range(12):
  H=rng.uniform(-.1,.1,(2,2));u=(p@H.T).ravel();truth=np.array([H[0,0],H[1,1],H[0,1]+H[1,0]]);eps=np.einsum('egij,ej->egi',B,u[ix]);R=rng.normal(size=(3,3));C=R.T@R+np.eye(3);stress=np.einsum('ij,egj->egi',C,eps);local=np.einsum('eg,egij,egi->ej',wt,B,stress);f=np.bincount(ix.ravel(),weights=local.ravel(),minlength=nd);energy=.5*np.einsum('eg,egi,egi->',wt,eps,stress);er=[float(np.max(abs(eps-truth))),float(max(abs(f[fi]))),float(abs(energy-.5*truth@C@truth))];assert max(er)<1e-12;patch.append(er)
# Direct hereditary integral versus polynomial moments for arbitrary ramps and off-grid rates
errors=[]
for i in range(100):
 h=float(rng.uniform(.02,2));lam=float(10**rng.uniform(-3,2));n=int(rng.integers(3,15));inc=rng.normal(size=n);q=np.exp(-lam*h);g=-np.expm1(-lam*h)/(lam*h)
 for k in range(1,n+1):
  direct=sum(quad(lambda s:np.exp(-lam*(k*h-s))*inc[j]/h,j*h,(j+1)*h,epsabs=1e-12)[0] for j in range(k));m=g*(inc[:k]@q**np.arange(k-1,-1,-1));errors.append(abs(direct-m))
assert max(errors)<1e-11
out={'exact_integer_upper_checks':len(checks),'max_upper_overhead':max(checks),'median_upper_overhead':float(np.median(checks)),'affine_patch_tests':len(patch),'max_strain_error':max(p[0] for p in patch),'max_interior_residual':max(p[1] for p in patch),'max_energy_error':max(p[2] for p in patch),'direct_integral_checks':len(errors),'max_integral_error':max(errors)}
(P/'checks.json').write_text(json.dumps(out,indent=2));print(out)
