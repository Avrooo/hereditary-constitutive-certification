"""Spatial antiplane MECR specialization: full FE displacement and admissible stress/internal fields.
Homogeneous scalar generalized Maxwell model, prescribed body load and zero Dirichlet data.
Not reproduction of published 2D vector elastodynamic example."""
from mecr import *
from scipy.linalg import eigh,qr,solve_triangular
from numpy.polynomial.legendre import leggauss
from scipy.sparse import coo_matrix

def mechanics(n,nt,gamma):
 z=np.load(B/f'fe_{n}_{nt}_{gamma}.npz');U=z['U'];h=1/n;nd=(n+1)**2;pts=np.array([(i*h,j*h) for j in range(n+1) for i in range(n+1)]);cells=np.array([[j*(n+1)+i,j*(n+1)+i+1,(j+1)*(n+1)+i,(j+1)*(n+1)+i+1] for j in range(n) for i in range(n)]);free=np.flatnonzero(np.all((pts>0)&(pts<1),axis=1));ii=np.broadcast_to(cells[:,:,None],(len(cells),4,4)).ravel();jj=np.broadcast_to(cells[:,None,:],(len(cells),4,4)).ravel();g,w=leggauss(7);g=(g+1)/2;w=w/2;bs=[];ws=[];ns=[];gr=[]
 for y,wy in zip(g,w):
  for x,wx in zip(g,w):
   bs.append(np.array([[-(1-y),1-y,-y,y],[-(1-x),-x,1-x,x]])/h);ws.append(wx*wy*h*h);ns.append([(1-x)*(1-y),x*(1-y),(1-x)*y,x*y]);X=pts[cells[:,0],0]+h*x;Y=pts[cells[:,0],1]+h*y;gr.append(np.c_[(1-2*X)*Y*(1-Y),X*(1-X)*(1-2*Y)])
 bs=np.array(bs);ws=np.array(ws);ns=np.array(ns);gr=np.stack(gr,axis=1)
 def mat(a):return coo_matrix((np.tile(a.ravel(),len(cells)),(ii,jj)),shape=(nd,nd)).tocsr()[free,:][:,free].toarray()
 K=mat(np.einsum('g,gia,gib->ab',ws,bs,bs));M=mat(np.einsum('g,ga,gb->ab',ws,ns,ns));y=[]
 for k in range(1,nt+1):
  t=k/nt;c=t*t+sum(2*mass*(t/r+np.expm1(-r*t)/r**2) for mass,r in [(.5,.3),(1.,2.)]);true=t*t*gr;flux=c*gr+gamma*np.sum(true**2,axis=-1)[:,:,None]*true
  y.append(np.bincount(cells.ravel(),weights=np.einsum('g,gia,egi->ea',ws,bs,flux).ravel(),minlength=nd)[free])
 y=np.array(y);u=U[1:,free];lam,V=eigh(K,M);assert np.max(abs(V.T@M@V-np.eye(len(lam))))<1e-9
 return K,M,u,y,lam,V

def fit_spatial(u,y,K,M,lam,V,kappa):
 nt=len(u);p=u@M@V;z=(y@V)/lam;d=len(lam);ie=np.arange(nt)*5;iv=np.setdiff1d(np.arange(5*nt),ie);keep=np.flatnonzero(np.arange(6*nt)%6!=5)
 def evaluate(x,full=False):
  E,b=system(x,np.zeros(nt),np.zeros(nt),1.);E=E[keep];Pe=E[:,ie];Q=E[:,iv];mass,rate=parameters(x);B0=np.zeros((5*nt,d));B0[::5]=-z/np.sqrt(mass[0]*nt)
  q,r=qr(Q,mode='economic');C=Pe-q@(q.T@Pe);D=B0-q@(q.T@B0);s,T=eigh(C.T@C);s=np.maximum(s,0);a=kappa/(nt*lam);v=T@((T.T@(C.T@D)+ (T.T@p)*a)/(s[:,None]+a));ivv=solve_triangular(r,q.T@(B0-Pe@v));re=(Pe@v+Q@ivv-B0)*np.sqrt(lam);rd=(v-p)*np.sqrt(kappa/nt)
  # E has 1/sqrt(nt); objective data penalty also 1/nt. Use correct a below via scaled normal equation.
  if full:return re,rd,v,ivv
  return np.r_[re.ravel(),rd.ravel()]
 # fix normal equation weighting to match time-integrated data objective
 start=np.array([0.,0.,0.,np.log(.5),np.log(3.)]);fit=least_squares(evaluate,start,bounds=([-8]*3+[-5]*2,[8]*3+[5]*2),max_nfev=120,ftol=1e-9,xtol=1e-9,gtol=1e-8);re,rd,v,ivv=evaluate(fit.x,True);e,r=parameters(fit.x);parts=np.sum(re.reshape(nt,5,d)**2,axis=(0,2))/2;corr=(v-p)@V.T
 return dict(total=float(parts.sum()+np.sum(rd**2)/2),energy=float(parts[:3].sum()),dissipation=float(parts[3:].sum()),data=float(np.sum(rd**2)/2),max_u_correction=float(np.max(abs(corr))),masses=e.tolist(),rates=r.tolist(),nfev=fit.nfev,outer_status=fit.status),v,ivv

def run_spatial():
 rows=[]
 for n,nt in [(4,4),(8,8),(16,16)]:
  data=[mechanics(n,nt,g) for g in (0,20)];scale=max(np.max(abs(d[3])) for d in data)
  for gamma,(K,M,u,y,lam,V) in zip((0,20),data):
   p=np.vstack([np.zeros((1,u.shape[1])),u]);du=np.diff(p,axis=0)@K.T;aa=np.array([[du[k-s-1,i]/scale if s<k else 0. for s in range(nt)] for k in range(1,nt+1) for i in range(u.shape[1])]);yy=y.ravel()/scale
   cert=solve(aa,yy,[4.],tol=1e-7,maxiter=100,mode='joint',time_limit=10);np.savez_compressed(P/f'spatial_input_{n}_{gamma}.npz',A=aa,y=yy,K=K,M=M,u=u,load=y,V=V,lam=lam,scale=scale);(P/f'spatial_cert_{n}_{gamma}.json').write_text(json.dumps(cert,indent=2))
   for kap in (1.,100.,10000.):
    r,v,iv=fit_spatial(u,y,K,M,lam,V,kap);row=dict(n=n,nt=nt,gamma=gamma,kappa=kap,cert_lower=cert['lower'],cert_upper=cert['upper'],cert_gap=cert['gap'],**r);rows.append(row);np.savez_compressed(P/f'spatial_fields_{n}_{gamma}_{int(kap)}.npz',corrected_modal=v,internal_modal=iv);print(row,flush=True)
    with open(P/'spatial_mecr_results.csv','w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':run_spatial()
