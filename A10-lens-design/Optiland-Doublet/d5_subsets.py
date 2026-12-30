"""Profile the same 8 optical terms along any subset of the 6 signed
heights. Use all local roots of a low-degree polynomial plus endpoints.
Local interpolation is centred at the midpoint of the feasible interval.
"""
from d5_modes6 import *
from functools import lru_cache
@lru_cache(None)
def bands():
    return json.loads(Path('runs/d5_multiband.json').read_text())['axes']
def margins(Y,L,f,sign,order):
    u,H,T,W,K,A=Y[:,:6].T
    y,b,a=sign.T;n,m=L[:,:,1].T
    return np.column_stack([order*u,y*H,b*W,a*A,
        order*(T-2.*u/(n*f)),order*(K-2.*u/(m*f)),W-H,(W+A-K)*a*b])
def region(Y,L,f,key,sign,order,lo=.275,hi=3.5):
    use=np.array([int(name in key)for name in 'uHTWKA'])
    X=Y[:,:6]
    raw=margins(X,L,f,sign,order)
    slope=margins(X*use[None,:],L,f,sign,order)
    # If all variables of a homogeneous inequality are scaled, a
    # positive factor cannot change its sign. In particular at zero
    # gap, a tiny rounding residue must never force an entire interval
    # to collapse. Positive factors preserve the four sign restrictions.
    for col,idx in enumerate(((0,2),(0,4),(1,3),(3,4,5)),4):
        if np.all(use[list(idx)]):slope[:,col]=0.
    nz=slope!=0.
    t=1.-raw/np.where(nz,slope,1.)
    lower=np.where(slope>0.,t,lo).max(1).clip(min=lo)
    upper=np.where(slope<0.,t,hi).min(1).clip(max=hi)
    impossible=np.any((~nz)&(raw< -1.e-10),axis=1)|(lower>1.+1.e-9)|(upper<1.-1.e-9)
    lower[impossible]=1.;upper[impossible]=1.
    return use,np.minimum(lower,1.),np.maximum(upper,1.)
@lru_cache(None)
def nodes6(degree):
    x=np.cos(np.arange(degree+1)*np.pi/degree)
    inv=np.linalg.inv(np.vander(x,degree+1,increasing=True))
    return x,inv
def interpolated(Y,L,f,key,goal,nom,use,center,width,scale=None):
    low,high=bands()[key]['all']
    grid,inv=nodes6(high-low)
    t=center[:,None]+width[:,None]*grid[None,:]
    y=Y[:,None,:6]*(1.+(t[:,:,None]-1.)*use)
    w=amplitudes6(y,L,f,goal,nom)
    v=w/t[:,:,None]**low
    coeff=(inv@v).transpose(0,2,1)
    if scale is not None:coeff=coeff*scale[None,:,None]
    return coeff,low
def localder(co,low,center,width):
    val=conv(co,co)
    j=np.arange(val.shape[1])
    raw=val*(j+2*low)*width[:,None]
    raw[:,:-1]+=val[:,1:]*j[1:]*center[:,None]
    return raw
def best6(Y,L,f,key,goal,nom,sign,order,scale=None,ratio=2.6,stats=False):
    use,lo,hi=region(Y,L,f,key,sign,order,1./ratio,ratio)
    center=.5*(lo+hi);w=.5*(hi-lo)
    co,low=interpolated(Y,L,f,key,goal,nom,use,center,w,scale)
    p=localder(co,low,center,w)
    idx=np.flatnonzero((w>1.e-11)&np.isfinite(p).all(1))
    i,_,r=proots(p[idx],-1.,1.)
    ii=idx[i];tt=center[ii]+w[ii]*r
    rows=np.arange(len(Y))
    all_i=np.r_[rows,rows,rows,ii]
    all_t=np.r_[np.ones_like(lo),lo,hi,tt]
    yy=Y[all_i,:6]*(1.+(all_t[:,None]-1.)*use)
    def more(a,d):
        a=np.asarray(a)
        return a[all_i]if a.ndim>d else a
    v=amplitudes6(yy,L[all_i],more(f,0),more(goal,1),more(nom,2))
    if scale is not None:v=v*scale
    cost=np.sum(v*v,axis=1)
    cost=np.where(np.isfinite(cost),cost,np.inf)
    b=np.full(len(Y),np.inf);np.minimum.at(b,all_i,cost)
    win=np.full(len(Y),len(cost),int)
    good=(b[all_i]==cost)
    np.minimum.at(win,all_i[good],np.flatnonzero(good))
    y=Y.copy();y[:,:6]=yy[win]
    if y.shape[1]==7:y[:,6]=y[:,0]/f
    if not stats:return y
    return y,b,all_t[win],len(ii),cost[:len(Y)],p,co,low,center,w,use
def evaluate(raw,x):
    return eval6(raw,x,0)
def verify4(tag='d5_local',N='2400'):
    X,I=archived(int(N))
    L=G[I];Y=encode(X,L)
    ok=np.all((abs(Y[:,:6])>1.e-4)&(abs(Y[:,:6])<30.),axis=1)
    I=I[ok];X=X[ok];Y=Y[ok];L=L[ok]
    goal,nom=targets(srcdata('d5_bestApex'),'match')
    f=X[:,8]+100.;order=np.sign(V[I[:,1]]-V[I[:,0]])
    sign=np.sign(Y[:,[1,3,5]])
    good=np.min(margins(Y,L,f,sign,order),axis=1)>-1.e-9
    X,I,Y,L,sign,order,f=[v[good]for v in (X,I,Y,L,sign,order,f)]
    report=dict(total=len(X),axes=[],compared=0,lost=0)
    tic=time.monotonic();directions=bands()
    rng=np.random.default_rng(633987)
    for key in directions:
        y,b,t,n,val,p,C,m,center,w,use=best6(Y,L,f,key,goal,nom,sign,order,stats=True)
        assert np.all(b<=val)and np.min(margins(y,L,f,sign,order))> -1.e-8
        x=rng.uniform(-1.,1.,len(X));s=center+x*w
        m1=evaluate(C,x)*s[:,None]**m
        u=Y[:,:6]*(1.+(s[:,None]-1.)*use)
        v=amplitudes6(u,L,f,goal,nom)
        dv=np.max(abs(v-m1)/(1.+abs(v)),1)
        q=center+(x+1.e-20j)*w
        u=Y[:,:6]*(1.+(q[:,None]-1.)*use)
        v=amplitudes6(u,L,f,goal,nom)
        ref=np.sum(v*v,1).imag/1.e-20
        der=dotpoly(p,x)*s**(2*m-1)
        de=abs(der-ref)/(1.+abs(ref))
        # A small independent mesh can catch missed minima without being
        # used as a replacement in this validation run.
        ids=rng.choice(len(f),min(64,len(f)),False)
        ss=center[ids,None]+w[ids,None]*np.linspace(-1.,1.,161)
        u=Y[ids,None,:6]*(1.+(ss[:,:,None]-1.)*use)
        v=amplitudes6(u,L[ids],f[ids],goal,nom)
        best=np.sum(v*v,2).min(1)
        loss=(b[ids]-best)/(1.+best)
        lost=int(sum(loss>1.e-8))
        report['compared']+=len(ids);report['lost']+=lost
        rec=dict(key=key,degree=p.shape[1]-1,roots=n,gains=int(sum(b<val-1.e-10)),values=np.quantile(dv,[.5,.99,1.]).tolist(),
            derivative=np.quantile(de,[.5,.99,1.]).tolist(),loss=float(max(loss)),lost=lost)
        report['axes'].append(rec)
        if len(key)==1 or lost:print(key,n,rec['values'],rec['derivative'],rec['loss'],lost,flush=True)
    report['elapsed']=time.monotonic()-tic
    print('directions',len(directions),report['compared'],report['lost'],report['elapsed'],flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(report,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
