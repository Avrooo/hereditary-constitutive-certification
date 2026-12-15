"""Strict residual-based estimator pilot for the linear manufactured generating law.
Uses known equilibrated polynomial flux and known temporal regularity, not exact nodal
errors, to compute E_k. The analytic solution is used only to check effectivity.
"""
from run import *
from math import isqrt
from functools import lru_cache
SCALE=10**18

def outward(l,h):
    return F((l*SCALE).__floor__(),SCALE),F((h*SCALE).__ceil__(),SCALE)

def sqrtup(x):
    assert x>=0
    if x==0:return F(0)
    a=(x.numerator*SCALE*SCALE+x.denominator-1)//x.denominator
    z=isqrt(a);return F(z+(z*z<a),SCALE)

def mid(v):return (v[0]+v[1])/2

def rad(v):return (v[1]-v[0])/2

@lru_cache(None)
def m_bounds(nt,k):
    lo=hi=F(1)
    for rate,m in [(F(3,10),F(1,2)),(F(2),F(1))]:
        l1,h1=expneg(rate*F(k,nt));l2,h2=expneg(rate*F(k+1,nt));fac=m*nt/rate
        lo+=fac*(l1-h2);hi+=fac*(h1-l2)
    return outward(lo,hi)

def energy(v,n):
    # exact integral of squared Q1 gradient on square cells, no quadrature rounding.
    q=F(0)
    for j in range(n):
      for i in range(n):
        k=j*(n+1)+i;a,b,c,d=[v[z] for z in (k,k+1,k+n+1,k+n+2)]
        # integral of square of linear derivative in transverse coordinate
        x0,x1=b-a,d-c;y0,y1=c-a,d-b
        q+=(x0*x0+x0*x1+x1*x1+y0*y0+y0*y1+y1*y1)/3
    return q

def norm(v,n):return sqrtup(energy(v,n))

def run_residual(n,nt):
    f=np.load(P/f'fe_{n}_{nt}_0.npz');u=[[F.from_float(float(v)) for v in row] for row in f['U']];p=projected(f['U'],weights(n));inc=[[b-a for a,b in zip(u[k],u[k+1])] for k in range(nt)];inorm=[norm(v,n) for v in inc];mb=[m_bounds(nt,j) for j in range(nt)];m0=mb[0][0];pn=sqrtup(A[0]);assert A[0]==F(1,45)
    # Bound on interpolation defect in the generating constitutive flux.
    d=F(5,2)*pn/(4*nt*nt); Es=[F(0)];Et=[F(0)];obs=[]
    for k in range(1,nt+1):
      cb=outward(*c_bounds(F(k,nt)));c=mid(cb);sig=[sum(mid(mb[j])*inc[k-j-1][i] for j in range(k)) for i in range(len(u[0]))]
      cross=A[0]*sum(mid(mb[j])*(p[k-j][0]-p[k-j-1][0]) for j in range(k))
      res2=c*c*A[0]-2*c*cross+energy(sig,n);assert res2>=0
      R=sqrtup(res2)+rad(cb)*pn+sum(rad(mb[j])*inorm[k-j-1] for j in range(k))
      cs=[max(F(0),mb[k-i-1][1]-mb[k-i][0]) for i in range(1,k)]
      # Separate recurrence: flux residual and temporal interpolation terms.
      es=(R+sum(z*Es[i] for i,z in enumerate(cs,1)))/m0;et=(d+sum(z*Et[i] for i,z in enumerate(cs,1)))/m0
      # Round upward to avoid unnecessary growth of exact rational denominators.
      es=outward(es,es)[1];et=outward(et,et)[1];Es.append(es);Et.append(et)
      t=F(k,nt);actual2=t**4*A[0]-2*t*t*A[0]*p[k][0]+energy(u[k],n);assert actual2>=0 and actual2<=(es+et)**2
      obs.append(dict(n=n,nt=nt,step=k,residual=float(R),temporal_defect=float(d),residual_contribution=float(es),temporal_contribution=float(et),H1_upper=float(es+et),actual_H1=float(sqrtup(actual2))))
    ell=[sqrtup(integral(sp.diff(v,x)**2+sp.diff(v,y)**2))/abs(a) for v,a in zip(vs,A)]
    # projected observation bound, at terminal time (same probes as CM07-A/B).
    node_res=W*max(ell)*(Es[-1]+max(Es));node_time=W*max(ell)*(Et[-1]+max(Et));interp=W/F(4*nt*nt)
    rec=dict(n=n,nt=nt,terminal_residual_allowance=float(node_res),terminal_time_solve_allowance=float(node_time),interpolation_allowance=float(interp),total_allowance=float(node_res+node_time+interp),actual_projected_nodal_allowance=float(allowances(p,nt,[F(1)])[0]),max_effectivity=max(r['H1_upper']/r['actual_H1'] for r in obs if r['actual_H1']>0))
    print(rec,flush=True);return obs,rec

if __name__=='__main__':
    rs=[];ss=[]
    for n,nt in [(4,4),(8,4),(16,8),(32,8)]:
      a,b=run_residual(n,nt);rs+=a;ss.append(b)
    for name,data in [('residual_linear_steps',rs),('residual_linear_summary',ss)]:
      with open(P/f'{name}.csv','w') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
