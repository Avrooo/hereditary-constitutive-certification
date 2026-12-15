"""Proportional signed-memory FE negative controls using archived Q1 setup.
All tensor families share a signed scalar kernel, so a single FE solve produces
exact proportional displacement histories in the discrete model (up to numerical solve error).
The signed class is a mathematical control, not a thermodynamically admissible material.
"""
import sys,json
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'cm04_core'))
from q1 import setup

def run(n,kind):
 p,e,ix,B,wt,bd,move,free=setup(n,kind);nd=2*len(p);I=np.broadcast_to(ix[:,:,None],(len(e),8,8)).ravel();J=np.broadcast_to(ix[:,None,:],(len(e),8,8)).ravel()
 a=np.array([.75,.25,np.sqrt(3)/4]);Ds=[np.array([[4/3,-2/3,0],[-2/3,4/3,0],[0,0,1.]]),np.array([[1.,1,0],[1,1,0],[0,0,0]]),np.outer(a,a)]
 Ks=[coo_matrix((np.einsum('eg,egia,ij,egjb->eab',wt,B,D,B).ravel(),(I,J)),shape=(nd,nd)).tocsr() for D in Ds];K=sum(Ks);u=np.zeros(nd);u[move]=.02;u[free]=spsolve(K[free,:][:,free],-(K@u)[free]);r=K@u
 # Single ramp followed by hold. Transformed weights 5/4 at 1, -1/4 at 1/5.
 # m0=1, m1=6/5, m2=31/25: positive tangent m0 but increasing hold response.
 m=[F(5,4)-F(1,4)*F(1,5)**k for k in range(3)];forces=np.array([float(v)*r for v in m]);U=np.array([np.zeros(nd),u,u,u]);virtual=u/.02
 # Direct quadrature of unit-family internal work; same probe and strain history for each time.
 strain=np.einsum('egij,ej->egi',B,u[ix]);vs=np.einsum('egij,ej->egi',B,virtual[ix]);co=np.array([np.einsum('eg,egi,ij,egj->',wt,vs,D,strain) for D in Ds]);assert min(co)>0
 # Fix the observation matrix to exact decimal coefficients, preserving the hold structure.
 # The signed witness is exact for this reference observation system.
 S=10**12;c=[F(int(round(v*S)),S) for v in co];y=[sum(c)*v for v in m];lower=(y[1]-y[0])/2
 assert all(v>0 for v in c) and lower>F(1,100000)
 measured=np.array([virtual@v for v in forces]);diff=max(abs(measured-np.array(list(map(float,y)))))
 # For any nonnegative spectrum, moment m1<=m0. w=(-1/2,1/2,0) is an exact separator on rounded rows.
 # This conclusion also holds for the unrounded *ideal proportional history* with positive coefficients.
 eq=max(abs(forces[:,free]).ravel());assert eq<1e-10 and diff<1e-10
 np.savez_compressed(P/f'v3_signed_{kind}_{n}.npz',points=p,elements=e,U=U,forces=forces,probe=virtual,coefficients=co)
 return dict(geometry=kind,n=n,elements=len(e),dofs=nd,free_equilibrium_residual=float(eq),work_rounding_difference=float(diff),positive_family_work=list(map(float,c)),signed_moments=list(map(str,m)),signed_witness_residual=0,positivity_lower=float(lower),positivity_lower_exact=str(lower),dual=['-1/2','1/2','0'])
if __name__=='__main__':
 out=[run(n,g) for n in [12,24] for g in ['hole','notch']];print(json.dumps(out,indent=2));(P/'v3_signed_fe.json').write_text(json.dumps(out,indent=2))
