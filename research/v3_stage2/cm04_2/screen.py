import numpy as np, sympy as sp, json, time
from scipy.optimize import linprog
from scipy.linalg import qr
from pathlib import Path
from fractions import Fraction as F
P=Path(__file__).parent; S=10**10; X=10**12

def signed_screen(A,y):
    t=time.perf_counter();ai=np.rint(A*S).astype('int64');yi=np.rint(y*S).astype('int64');A=ai/S;y=yi/S;n,c=A.shape
    s=linprog(np.r_[np.zeros(c),1],A_ub=np.vstack([np.c_[A,-np.ones(n)],np.c_[-A,-np.ones(n)]]),b_ub=np.r_[y,-y],bounds=[(None,None)]*c+[(0,None)],method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not s.success:return dict(status=s.message)
    m=[round(float(v)*X) for v in s.x[:-1]];up=F(max(abs(int(b)*X-sum(int(a)*v for a,v in zip(row,m))) for row,b in zip(ai,yi)),S*X)
    w=s.ineqlin.marginals[:n]-s.ineqlin.marginals[n:];ix=np.flatnonzero(abs(w)>1e-10);low=sp.Rational(0);sz=0
    if s.fun>1e-7:
        _,_,piv=qr(A.T,pivoting=True,mode='economic');ids=list(dict.fromkeys(list(ix)+list(piv[:c])))
        if len(ids)<=c:ids+=list(i for i in range(n) if i not in ids)[:c+1-len(ids)]
        for subset in (ix,ids):
            mat=sp.Matrix(ai[subset,:].T.tolist());ns=mat.nullspace()
            for v in ns:
                v=v/sum(abs(a) for a in v);v=v if sum(int(yi[i])*a for i,a in zip(subset,v))>=0 else -v;assert mat*v==sp.zeros(c,1)
                l=sum(int(yi[i])*a for i,a in zip(subset,v))/S
                if l>low:low=l;sz=sum(bool(a) for a in v)
            if float(low)>=s.fun-1e-8:break
    assert F(int(low.p),int(low.q))<=up
    return dict(n=n,c=c,numeric_opt=float(s.fun),lower=float(low),upper=float(up),support=sz,active=len(ix),lower_exact=str(low),upper_exact=str(up),seconds=time.perf_counter()-t)
if __name__=='__main__':
    res=[]
    for f in sorted((P/'data').glob('*.npz')):
        z=np.load(f);a=signed_screen(z['A'],z['y']);a['name']=f.stem;res.append(a);print(a['name'],a.get('numeric_opt'),a.get('lower'),a.get('upper'),a.get('support'),flush=True);(P/'screen.json').write_text(json.dumps(res,indent=2))
