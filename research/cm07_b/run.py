from base import *
from solver_progress import support,f_bounds
import time, functools
P=Path(__file__).resolve().parent
EPS=F(1,10); WIDTH=F(2,25); NUM=F(1,10**7)
@functools.lru_cache(None)
def history(n,nt,gamma):
    t=time.perf_counter(); U,stat=forward(n,nt,float(gamma)); p=projected(U,weights(n)); elapsed=time.perf_counter()-t
    np.savez_compressed(P/f'fe_{n}_{nt}_{gamma}.npz',U=U,n=n,nt=nt,gamma=gamma)
    return p,elapsed,stat

def allowances(p,nt,ts):
    en=[[F(k,nt)**2-v for v in row] for k,row in enumerate(p)]
    node=W*max(abs(en[int(t*nt)][i]-en[j][i]) for t in ts for i in range(2) for j in range(int(t*nt)+1))
    temporal=W/F(4*nt**2)
    return node,temporal

@functools.lru_cache(None)
def prescribed(n,nt):
    hx=hat_moments(n,4); nod=[F(i,n)*(1-F(i,n)) for i in range(n+1)]
    z=[sum(a*b[k] for a,b in zip(nod,hx)) for k in range(5)]
    vals=[]
    for v,a in zip(vs,A):
        pol=sp.Poly(-sp.diff(v,x,2)-sp.diff(v,y,2),x,y)
        vals.append(sum(rat(c)*z[i]*z[j] for (i,j),c in pol.terms())/a)
    return [[F(k,nt)**2*v for v in vals] for k in range(nt+1)]

def off_targets(t):
    rate=F(7,4); l,h=expneg(rate*t); lo=2*W*(t/rate+(l-1)/rate**2); hi=2*W*(t/rate+(h-1)/rate**2)
    return [(lo,hi)]*2

@functools.lru_cache(None)
def get_case(n,nt,gamma,lab,kind):
    ts=[F(1)] if lab=='terminal' else times
    if kind=='offgrid':
        t0=time.perf_counter();p=prescribed(n,nt);elapsed=time.perf_counter()-t0;stat={}
    else:p,elapsed,stat=history(n,nt,gamma)
    node,temp=allowances(p,nt,ts);mat,yb=make_system(p,nt,ts,gamma)
    if kind=='offgrid':yb=[v for t in ts for v in off_targets(t)]
    aa=np.array(mat,float);yy=np.array([(a+b)/2 for a,b in yb],float)
    da=max(abs(F.from_float(float(aa[i,j]))-mat[i][j]) for i in range(len(mat)) for j in range(nt));dy=max(max(abs(F.from_float(float(v))-a),abs(F.from_float(float(v))-b)) for v,(a,b) in zip(yy,yb));ass=dy+W*nt*da
    return p,elapsed,stat,node,temp,mat,yb,aa,yy,ass

def decision(l,u,eps):return 'compatible' if u<=eps else 'incompatible' if l>eps else 'unresolved'
records={}; traces=[]
def evaluate(n,nt,gamma,lab,kind,mode,grid=9,num=NUM):
    key=f'{kind}_{lab}_{gamma}_{n}_{nt}_{mode}_{grid}_{num.denominator}'
    if key in records:return records[key]
    p,elapsed,stat,node,temp,mat,yb,aa,yy,ass=get_case(n,nt,gamma,lab,kind)
    s=solve(aa,yy,[4.],tol=float(num),maxiter=80,mode=mode,grid_n=grid,allgrid=(mode=='fixed'),time_limit=8)
    dl=max(F(0),F(s['rounded_lower'])-F(s['rounding'])-ass);du=F(s['rounded_upper'])+F(s['rounding'])+ass
    eta=node+temp;cl=max(F(0),dl-eta);cu=du+eta
    ref=F(0) if kind=='offgrid' or gamma==0 else exact_reference(gamma) if lab=='terminal' else None
    if ref is not None:assert cl<=ref<=cu
    r=dict(key=key,kind=kind,lab=lab,gamma=gamma,n=n,nt=nt,mode=mode,grid=grid,nodal=float(node),temporal=float(temp),assembly=float(ass),lower=float(dl),upper=float(du),continuum_lower=float(cl),continuum_upper=float(cu),width_bound=float(du-dl+2*eta),actual_width=float(cu-cl),numerical_gap=float(du-dl),iterations=s['iterations'],rates=s['rates'],status=s['status'],forward_seconds=elapsed,solver_seconds=s['seconds'],cell_steps=n*n*nt,ref=None if ref is None else float(ref))
    d=dict(row=r,exact={k:str(v) for k,v in dict(node=node,temp=temp,ass=ass,dl=dl,du=du,cl=cl,cu=cu,width=du-dl+2*eta).items()},projection=[[str(v) for v in a] for a in p],matrix=[[str(v) for v in a] for a in mat],target_bounds=[[str(a),str(b)] for a,b in yb],solver=s,forward_stats=stat)
    (P/f'cert_{key}.json').write_text(json.dumps(d,indent=2)); records[key]=d
    print(key,'eta',float(node),float(temp),'gap',r['numerical_gap'],'width',r['width_bound'],'iters',r['iterations'],flush=True)
    return d

def policy(gamma,lab,kind,method,width,eps,num,maxn=64,maxnt=64):
    n=nt=4;grid=9; total=0; solves=0; used=set(); results=[]
    for i in range(18):
        mode='fixed' if method=='uniform_all' else 'joint'
        d=evaluate(n,nt,gamma,lab,kind,mode,grid,num);r=d['row']; ex={k:F(v) for k,v in d['exact'].items()};
        if (n,nt) not in used:total+=n*n*nt;used.add((n,nt))
        solves+=r['iterations']; dec=decision(ex['cl'],ex['cu'],eps)
        ok=ex['width']<=width and dec!='unresolved'
        if ok:act='stop'
        elif method=='adaptive':
            if ex['du']-ex['dl']>num and ex['du']-ex['dl']>2*max(ex['node'],ex['temp']):act='numerical_limit'
            elif ex['node']>=ex['temp'] and n<maxn:act='space'
            elif nt<maxnt:act='time'
            elif n<maxn:act='space'
            else:act='budget'
        else:
            if method=='uniform_all' and ex['du']-ex['dl']>num and grid<257:act='uniform_grid'
            elif n<maxn and nt<maxnt:act='uniform_space_time'
            else:act='budget'
        tr=dict(policy=method,kind=kind,lab=lab,gamma=gamma,step=i,action=act,target_width=float(width),eps=float(eps),num_target=float(num),cumulative_cell_steps=total,cumulative_master_solves=solves,decision=dec,discrete_decision=decision(ex['dl'],ex['du'],eps),**{k:v for k,v in r.items() if k not in ['kind','lab','gamma']});traces.append(tr);results.append(tr)
        if act in ['stop','budget','numerical_limit']:break
        if act=='space':n*=2
        elif act=='time':nt*=2
        elif act=='uniform_grid':grid=2*grid-1
        else:n*=2;nt*=2
    return results[-1]

def save(finals):
    for name,rows in [('traces',traces),('summary',finals),('cases',[d['row'] for d in records.values()])]:
        with open(P/f'{name}.csv','w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=='__main__':
    finals=[]
    for g in [0,20]:
        for lab in ['terminal','four_times']:
            for method in ['adaptive','uniform_st']:
                finals.append(policy(g,lab,'forward',method,WIDTH,EPS,NUM,maxn=32,maxnt=32));save(finals)
    for method in ['adaptive','uniform_st','uniform_all']:
        finals.append(policy(0,'four_times','offgrid',method,F(1,50),F(1,50),F(1,10**6),maxn=64,maxnt=64));save(finals)
    print('DONE',len(records),len(traces),flush=True)
