"""Actual optical starts on the F-C affine line. The degree-26
polynomial proposes stationary points only. Rebuild the geometries
in rational coordinates and evaluate the original surfaces at each one.
"""
from d5_line8 import *
from d5_ringscan import grid as rg
import d5_sagfit as ref_grid
from d5_linescan import grid as lg
def real8(L,P,aff,goal,nom,f,g,beta=1.):
    T=coords(L,P,aff,g);n,m,h,u,v,S,Q,E,Pet=inputs(L,P).T
    full=back(L,P,T)
    _,_,k,z,A,c1,c2,c3,c4,B=full.T
    chief=P[:,2]+v*g;y=v-(m-1.)*c3*chief
    U=m*u-z;V=(m-1.)*(v+c3*chief)
    W=-(m+z);X=(m-1.)*(y+m*c4*(chief+k*y))
    D=B*(u-z/m**2)/(m-1.)**2
    H=A*(z/m**2+1.)/(m-1.)**2
    s=S+D*U**2+H*W**2-goal[0]
    q=Q+D*U*V+H*X*W-goal[1]
    e=E+D*V**2+H*X**2-goal[2]
    p=Pet+(m-1.)*(c3-c4)/m-goal[3]
    a,b=columns(L,P,nom)
    d=colors@(b+np.einsum('ntjk,nk->ntj',a,T))
    return np.column_stack([-s/(2*f*f),-q/(2*f),-e-.5*p,-e,beta*d[:,:,0],beta*f*d[:,:,1]])*coef
def fg(L,P,aff,goal,nom,f,g,beta=1.):
    w=real8(L,P,aff,goal,nom,f,g+1.e-22j,beta)
    r=w.real;v=w.imag/1.e-22
    return (r*r).sum(1),(r*v).sum(1),(v*v).sum(1)
def adjust(L,P,aff,goal,nom,f,g,beta=1.,loops=3):
    # Accept only actual decreases of the unexpanded merit.
    w=g.copy();p,a,b=fg(L,P,aff,goal,nom,f,w,beta)
    for _ in range(loops):
        t=w-np.clip(a/(b+1.e-20),-.02,.02)
        v,d,e=fg(L,P,aff,goal,nom,f,t,beta)
        ok=(v<p)&(t>=0.)&(t<=8.)
        w[ok]=t[ok];p[ok]=v[ok];a[ok]=d[ok];b[ok]=e[ok]
    return w,p,abs(a)/(1.e-16+np.sqrt(p*b))
def solve8(L,P,goal,nom,f,kind,mode='fc',limit=8.):
    beta=float(kind[3:] or '1.')
    A,b=columns(L,P,nom)
    T=line(A,b,mode);c=residual8(L,P,T,goal,nom,f,A,b)
    eq=critical(c,beta)
    ii=np.flatnonzero(np.isfinite(eq).all(1))
    i,j,g=proots(eq[ii],-1.e-8,limit);i=ii[i]
    # Real spherical geometry is required after polishing.
    M=L[i];U=P[i];aff=T[i]
    w,value,derivative=adjust(M,U,aff,goal,nom,f,g,beta)
    y=back(M,U,coords(M,U,aff,w))
    return i,j,y,T,value,derivative
def proposal(d,L,ids,style,kind,policy):
    P=front(d,L,ids,style)
    goal,nom=targets(d,policy)
    if ':'in kind:opt,mode=kind.split(':')
    else:opt,mode=kind,'fc'
    if opt.startswith('all'):
        i,j,Y,T,s,e=solve8(L,P,goal,nom,d['f'],opt,mode)
    elif opt=='gap':
        i=np.arange(len(L));j=np.zeros(len(L),int)
        A,b=columns(L,P,nom)
        T=line(A,b,mode);g=10.*d['x'][4]/d['f']+np.zeros(len(L))
        Y=back(L,P,coords(L,P,T,g))
        s=e=np.zeros(len(i))
    elif opt in ('s','q','r','p'):
        i,j,Y,T=solve_line(L,P,goal,nom,opt,mode)
        s=e=np.zeros(len(i))
    else:raise ValueError(kind)
    return i,j,Y,T,s,e,P,goal,nom
def grid(d,I,ids,method,group,cap,slot=-1):
    style,kind,*how=method.split('|')
    if kind=='six':return lg(d,I,ids,method,group,cap,slot)
    if kind=='ring':return rg(d,I,ids,style+'|sigma',group,cap,slot)
    if kind in ('baseline','back:ast'):return rg(d,I,ids,method,group,cap,slot)
    L=G[I];f=d['f']
    with np.errstate(all='ignore'):
        i,j,Y,T,s,e,P,goal,nom=proposal(d,L,ids,style,kind,how[0]if how else 'match')
        ok=viable(Y,I[i],f)&np.isfinite(Y).all(1)
        pick=np.flatnonzero(ok);ix=i[pick]
        X=recover(Y[pick],I[ix],f)
        h=mono(X,I[ix]);val=spectral_matrices(X,L[ix])[1]
        opt,_,mode=kind.partition(':')
        if mode=='min':
            a,b=columns(L[ix],P[ix],nom)
            M,v=equations(a,b,mode)
            test=np.max(abs((M@unpack(X,I[ix])[:,:,None])[:,:,0]+v),axis=1)
        else:
            mode=mode or 'fc'
            wx,wy=mode.split('+')if '+'in mode else (mode,mode)
            test=np.maximum(abs((val-nom)[:,:,0]@FC_WEIGHTS[wx]),abs((val-nom)[:,:,1]@FC_WEIGHTS[wy]))
        if opt in ('s','q','p','r'):
            er=h-goal
            if opt=='r':
                U=inputs(L[ix],P[ix])
                co=U[:,3]*er[:,1]-U[:,4]*er[:,0]
            else:co=er[:,{'s':0,'q':1,'p':3}[opt]]
            test=np.maximum(test,abs(co))
        check=(test<1.e-6)&np.isfinite(test)&np.isfinite(e[pick])&np.isfinite(s[pick])
    X=X[check];sel=pick[check];ix=ix[check]
    slotv=np.where(X[:,0]>=0.,10,0).astype(np.int32)if slot<0 else np.full(len(ix),slot,np.int32)
    R=assess0(X,I[ix],slotv,2,4);alive=R[:,0]<1.e8
    stats=np.array([len(I),len(i),sum(ok),sum(np.bincount(i[ok],minlength=len(I))>1),len(X),alive.sum(),
         sum(alive&(R[:,2]>-1.e-7)),sum(R[:,0]<.005),sum(alive&(R[:,1]<.0043))],int)
    meta=np.column_stack([ids[ix],Y[sel,3:5],j[sel],test[check],Y[sel,1],Y[sel,9],s[sel],e[sel]])
    return keep((X,I[ix],slotv,np.full(len(ix),group),R,meta),cap),stats
def run(tag='d5_backScan',keys='d5_bestApex,mix2',sample='14000',cap='64',seed='19721',
        methods='fixed|baseline,power|ring,fixed|gap,fixed|s,fixed|q,fixed|r,fixed|p,fixed|all,power|all,reduced|all,fixed|all:min,power|all:min,lens|all,prism|all,fixed|all|chrom0.5',
        slot='-1',exclude='1',order='0'):
    prev=charts.grid
    try:
        charts.grid=grid
        charts.run(tag,keys,sample,cap,seed,methods,slot,exclude,order)
    finally:charts.grid=prev
def check(tag='d5_stableLine',N='16000'):
    n=int(N);rng=np.random.default_rng(1497413)
    d=srcdata('d5_bestApex');f=d['f'];pool=pairs(1);ids=rng.choice(len(pool),int(N),False)
    I=pool[ids];L=G[I]
    P=front(d,L,ids,'pert244')
    goal,nom=targets(d,'match')
    A,b=columns(L,P,nom);aff=line(A,b)
    g=rng.uniform(.0001,.5,len(L))
    with np.errstate(all='ignore'):
        yy=back(L,P,coords(L,P,aff,g))
    good=np.isfinite(yy).all(1)&(np.max(abs(yy),axis=1)<24.)&(abs(yy[:,4])>.18)
    I,L,P,aff,g,Y,A,b=[v[good]for v in [I,L,P,aff,g,yy,A,b]]
    c=residual8(L,P,aff,goal,nom,f,A,b);X=recover(Y,I,f)
    t=real8(L,P,aff,goal,nom,f,g)
    w=fd.forward(X,I)-goal8(goal,nom,f)
    err=np.max(abs(w-t)/(1.+abs(w)),1)
    s,v,e=fg(L,P,aff,goal,nom,f,g)
    eq=critical(c)
    expanded=dotpoly(eq,g)*dotpoly(c['V'],g)/dotpoly(c['common'],g)**3
    up=pred(c,g+1.e-20j)
    sl=np.sum(up*up,1).imag/1.e-20
    de=abs(2.*v-sl)/(1.+abs(2.*v))
    raw=abs(2.*v-expanded)/(1.+abs(2.*v))
    q=[.5,.9,.99,.999,1.]
    print('new',len(L),np.quantile(err,q),flush=True)
    print('quotient',np.quantile(de,q),'expanded',np.quantile(raw,q),flush=True)
    assert err.max()<1.e-8 and np.quantile(de,.99)<1.e-7
    rep=dict(seed=1497413,total=len(L),direct=np.quantile(err,q).tolist(),quotient=np.quantile(de,q).tolist(),
         expanded=np.quantile(raw,q).tolist(),test_indices=np.argsort(raw)[-6:].tolist())
    Path('runs/'+tag+'.json').write_text(json.dumps(rep,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
