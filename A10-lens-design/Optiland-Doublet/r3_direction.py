"""Shoot along a selected material direction with a stationary-branch series.

The series is fixed before any endpoint ray evaluation. Use two independent
contours, never the endpoint lens to determine a coefficient or stop early.
"""
from r3_implicit import *


def directional(q,t,coef,k,radius,m):
    ph=np.exp(2j*np.pi*np.arange(m//2+1)/m)
    x=radius*ph
    v=sum(z[None,:]*(x[:,None]**j) for j,z in enumerate(coef))
    r=q.eval(v,x[:,None]*t)-q.y
    c=ph**(-k)*(2./m/radius**k)
    c[[0,-1]]*=.5
    a=(c@r).real
    return np.linalg.solve(q.H,-a[1:]),float(a[0])


def compute(tag,name,degree,k,rank=0):
    import cupy as cp
    t0=time.monotonic()
    seed=np.load('models/'+tag+'_seeds.npz')
    row=json.loads(Path('runs/'+tag+'.json').read_text())
    # Select a single pair by its real *coarse* result. For the main
    # negative-first anchor it is also the raw image-polynomial rank 1.
    j=int(np.argsort(seed['c'],kind='stable')[rank])
    pair=seed['i'][j]
    assert k in (-1,2,3,4)
    x=Profile(row['key'],k,cp)
    init=x.initialize()
    t=(coordinates(G[pair])-x.u0)/UNITS
    power=np.linalg.norm(t)
    h=min(.70,.48/max(power,1.e-9))
    y0=[x.x0,t@x.coef[1]]
    variants=[];energy=[]
    for radius,n in [(h,24),(.82*h,32)]:
        a=y0.copy();e=[]
        for d in range(2,degree+1):
            v,m=directional(x,t,a,d,radius,n)
            a.append(v);e.append(m)
        variants.append(np.array(a))
        energy.append(e)
    diffs=np.max(abs(variants[0]-variants[1]),axis=1)
    print('material',pair,'rank',j, [names[y]for y in pair],'normalized length',power)
    print('increments',np.max(abs(variants[0]),axis=1))
    print('discrepancy',diffs)
    n=len(y0)+degree-1
    z=vec(move(np.cumsum(variants[0],axis=0),np.tile(G[pair],(degree+1,1,1)),x.n,np)[0],G[pair])
    assert len(z)==n and np.all(np.isfinite(z))
    doc=dict(anchor=row['key'],pair=[names[y]for y in pair],seed=tag,screen_rank=j+1,
        real_rerank=rank+1,norm=power,series_order=degree,grid=k,contour=h,
        labels=x.fun.rays,initial=init,elapsed=time.monotonic()-t0,discrepancy=diffs.tolist(),
        max_abs_per_term=np.max(abs(variants[0]),axis=1).tolist())
    np.savez_compressed('models/'+name+'_series.npz',z=z,coeff=np.array(variants),energy=energy,pair=pair,t=t)
    Path('runs/'+name+'_series.json').write_text(json.dumps(doc,indent=2)+'\n')


def validation(name):
    from r3_compare import export,audit,save
    dat=np.load('models/'+name+'_series.npz')
    pair=dat['pair']
    results=[]
    for j,z in enumerate(dat['z']):
        r,v,s=measure(z,pair,10,5,0.)
        print('order',j,'RMS',r,'native',(r/20.)**2,'v',v)
        results.append(dict(degree=j,native_rms=r,max_violation=v,native_score=(r/20.)**2))
    # Only the pre-specified last coefficient sequence goes to official scoring.
    save(name,z,pair,10,5,0.)
    export(name)
    result=report(name)
    if result['eligible']:audit(name)
    Path('runs/'+name+'_eval.json').write_text(json.dumps(dict(terms=results,
        eligible=result['eligible'],official_score=result['score']),indent=2)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='eval':
        for k in sys.argv[2:]:validation(k)
    else:compute(*sys.argv[1:3],*map(int,sys.argv[3:]))
