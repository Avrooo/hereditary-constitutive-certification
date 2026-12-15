import numpy as np, sympy as sp, json
from pathlib import Path
P=Path(__file__).parent

def compress(A,y,w):
    A=sp.Matrix(A);y=sp.Matrix(y);w=sp.Matrix(w);I=[i for i,z in enumerate(w) if z];sgn=[sp.sign(w[i]) for i in I];x=sp.Matrix([abs(w[i]) for i in I]);V=sp.Matrix.vstack(A[I,:].T*sp.diag(*sgn),sp.ones(1,len(I)));c=sp.Matrix([sgn[j]*y[i] for j,i in enumerate(I)])
    while True:
        ns=V.nullspace()
        if not ns:break
        h=ns[0];h=h if c.dot(h)>=0 else -h
        step=min(x[i]/(-h[i]) for i in range(len(x)) if h[i]<0);x=x+step*h
        keep=[i for i in range(len(x)) if x[i]];I=[I[i] for i in keep];sgn=[sgn[i] for i in keep];x=x[keep,:];V=V[:,keep];c=c[keep,:]
    z=sp.zeros(A.rows,1)
    for i,s,v in zip(I,sgn,x):z[i]=s*v
    assert A.T*z==A.T*w and sum(abs(v) for v in z)==sum(abs(v) for v in w) and y.dot(z)>=y.dot(w)
    assert len(I)<=A.rank()+1
    return len(I)

def structural_checks():
    rng=np.random.default_rng(102);support=[]
    for _ in range(100):
        r=int(rng.integers(1,7));n=r+int(rng.integers(4,14));d=r+2;A=sp.Matrix(rng.integers(-4,5,(n,r)).tolist())*sp.Matrix(rng.integers(-3,4,(r,d)).tolist());w=[sp.Rational(int(a),1000) for a in rng.integers(-10,11,n)];y=rng.integers(-10,11,n).tolist();support.append(compress(A,y,w))
    deletions=0
    for r in range(1,13):
        q=[sp.Rational(i+1,r+1) for i in range(r)];V=sp.Matrix([[a**k for a in q] for k in range(r)]);m0=V*sp.ones(r,1);A=sp.Matrix.vstack(sp.eye(r),-sp.ones(1,r));y=A*m0+sp.ones(r+1,1);assert A.T*sp.ones(r+1,1)==sp.zeros(r,1)
        Vi=V.inv()
        for i in range(r+1):
            z=sp.ones(r,1)
            if i<r:z[i]=-r
            dz=Vi*z;t=min(sp.Rational(1,2),1/(2*(1+max(map(abs,dz)))),1/(2*(1+abs(sum(dz)))))
            weights=sp.ones(r,1)+t*dz;assert min(weights)>0 and sum(weights)<r+1
            e=y-A*(V*weights);assert max(abs(e[j]) for j in range(r+1) if j!=i)==1-t;deletions+=1
    maxerr=0
    for d in range(1,41):
        n=(d+2)//2;q,w=np.polynomial.legendre.leggauss(n);q=.05+.95*(q+1)/2;w=w/2
        maxerr=max(maxerr,max(abs(w@q**k-(1-.05**(k+1))/((k+1)*.95)) for k in range(d+1)))
    return dict(compressions=len(support),sharp_examples=12,deletion_witnesses=deletions,quadrature_tests=40,quadrature_max_error=float(maxerr))
if __name__=='__main__':
    out=structural_checks();(P/'structure.json').write_text(json.dumps(out,indent=2));print(out)
