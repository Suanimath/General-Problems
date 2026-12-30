"""Real-catalog targeting by the joint rear inverse in d5_rankback.
Exact d focal length, two Seidel targets and a third observable. The least
squares version uses the remaining two geometric and four spectral modes.
"""
from d5_rankback import *
def targets(d,mode):
    x,L,f=d['x'],d['L'],d['f']
    original=fd.exact(x,L)[0]
    a=original.copy()
    if mode=='zero':a*=0.
    elif mode.startswith('cal'):a-=fd.projections(x,L)*float(mode[3:]or '1.')
    elif mode.startswith('mono'):a[:4]-=fd.projections(x,L)[:4]*float(mode[4:]or '1.')
    elif mode.startswith('chrom'):a[4:]-=fd.projections(x,L)[4:]*float(mode[5:]or '1.')
    elif mode!='match':raise ValueError(mode)
    g=a/coef
    goal=np.array([-2.*f*f*g[0],-2.*f*g[1],-g[3],2.*(g[3]-g[2])])
    nom=np.column_stack([g[4:6]@colors,g[6:8]@colors/f])
    nom-=nom[1].copy()
    nom[:,1]+=1.
    if mode=='match':assert np.max(abs(nom-d['mat']))<1.e-10
    return goal,nom
def front(d,L,ids,method):
    c1,c2,t=lens1(d['x'],d['L'][None])[0]
    n0=d['L'][0,1]
    n=L[:,0,1];one=np.ones_like(n)
    h=1.-(n0-1.)*t*c1
    u=(n0-1.)*(c2*h-c1);v0=1.+(n0-1.)*t*c2
    if method=='fixed':return np.column_stack([one*c1,one*c2,n0*t/n])
    if method=='reduced':return np.tile([c1,c2,t],(len(L),1))
    if method=='power':
        a=(n0-1.)/(n-1.)
        return np.column_stack([a*c1,a*c2,t*one])
    if method=='lens':return np.column_stack([c1*one,c2*one,t*(n0-1.)/(n-1.)])
    if method in ('height','slope','color','prism','color2','ct'):
        # u is held constant along with two of height, chief angle,
        # relative curvature, central thickness and the F-C power change.
        N=d['L'][0];U=N-1.
        F,C=L[:,0,0],L[:,0,2]
        ud=U*(c2-c1)-U*U/N*c1*c2*t*n0
        delta=(ud[0]-ud[2])/(F-C)
        a=u/(n-1.)
        if method in ('height','slope'):
            g1=(1.-h)/(t*n0)*(n/(n-1.)) if method=='height'else h*c2-a
            g2=(g1+a)/h
            dt=(1.-h)/((n-1.)*g1)
        else:
            # u_N/(N-1) = d_c - (1-1/N)*c1*c2*t1
            # (u_F-u_C)/(F-C) = d_c - (1-1/(F*C))*c1*c2*t1
            b=(a-delta)/(1./n-1./(F*C))
            diff=a+(1.-1./n)*b
            if method=='prism':
                g1=b*(1.-1./n)/(v0-1.);g2=g1+diff
            elif method=='color':
                g2=b*(1.-1./n)/(1.-h);g1=g2-diff
            elif method=='color2':
                g1=(c1/(c2-c1))*diff;g2=g1+diff
            elif method=='ct':
                g1=(-diff+np.sign(c1+c2)*np.sqrt(diff*diff+4.*b/(t*n0)))*.5
                g2=g1+diff
            dt=b/(n*g1*g2)
        return np.column_stack([g1,g2,dt])
    if method.startswith('pert'):
        # Stable per pair across batches.
        seed=int(method[4:]);j=np.asarray(ids,dtype=np.uint64)
        def val(k):
            x=(j+(k+657)*seed)*np.uint64(0x9e3779b97f4a7c15)
            x=(x^(x>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
            x=(x^(x>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
            return np.asarray(x^(x>>np.uint64(31)),float)/2.**64-.5
        return np.column_stack([c1+.38*val(0),c2*np.exp(.22*val(1)),t*np.exp(.18*val(2))])
    raise ValueError(method)
def weighted(K,P,L,target,f,center=-1.,beta=1.):
    # X = [E + P/2, E, eps_1, eps_2, f*lat1, f*lat2] (weighted).
    X,den=spectral(K,P,L,center)
    y=X-np.broadcast_to(target,(len(L),3,2))[:,:,:,None]*den[:,None,None,:]
    x=np.einsum('lk,nkjp->njlp',colors,y).reshape(len(L),4,5)
    x=x*(coef[None,4:,None]*np.array([1.,1.,f,f])[None,:,None]*beta)
    S=poly(K,center,'sum')*coef[2];E=poly(K,center,'ast')*coef[3]
    W=terms(K,center)[6]*K[:,5,None]
    A=np.zeros((len(P),6,11))
    # Geometric equation numerator equals target minus response,
    # matching the negative geometric sign in score units.
    A[:,0]=mul(S,den);A[:,1]=mul(E,den)
    for j in range(4):A[:,2+j,:9]=mul(W,x[:,j])
    return A,mul(W,den)
def optimal(K,P,L,target,f,center=-1.,beta=1.):
    A,D=weighted(K,P,L,target,f,center,beta)
    N=conv(A,A)
    return (mul(N[:,1:]*np.arange(1,N.shape[1]),D)
        -2.*mul(N,D[:,1:]*np.arange(1,D.shape[1])))
def proposals(d,L,ids,shape,kind,policy,center=-1.,lo=-12.,hi=12.):
    P=front(d,L,ids,shape)
    goal,nom=targets(d,policy)
    K=state(L,P,goal)
    if kind.startswith('all'):
        beta=float(kind[3:] or '1.')
        eq=optimal(K,P,L,nom,d['f'],center,beta)
        ok=np.isfinite(eq).all(1)
        sel=np.flatnonzero(ok)
        i,j,r=proots(eq[ok],lo-center,hi-center);i=sel[i]
        Y,dev=evaluate(K[i],P[i],r+center)
    else:
        i,j,Y,dev=solve_rank(L,P,goal,kind,nom,lo,hi,center)
    return i,j,Y,dev,P,goal,nom
def error(y,h,target,goal,kind):
    monoerr=h-goal
    base=np.max(abs(monoerr[:,:2])/(1.+abs(goal[:2])),axis=1)
    if kind.startswith('all'):return base
    if ':' in kind:
        a,k=kind.split(':');e=(y-target)[:,:,0 if k=='x' else 1]@np.array(FC_WEIGHTS[a])
    else:
        v={'ast':(1.,0.),'pet':(0.,1.),'d':(1.,1.),'sum':(1.,.5),'mer':(1.,1./3.)}[kind]
        e=monoerr[:,2:]@np.array(v)
    return np.maximum(base,abs(e))
def grid(d,I,ids,method,group,cap,slot=-1):
    shape,kind,*mode=method.split('|')
    if kind=='baseline':return fd.grid(d,I,ids,'fixed|joint',group,cap,slot)
    L=G[I];f=d['f']
    with np.errstate(all='ignore'):
        i,j,Y,dev,P,goal,nom=proposals(d,L,ids,shape,kind,mode[0] if mode else 'match')
        ok=viable(Y,I[i],f)&np.isfinite(Y).all(1)
        sel=np.where(ok)[0];ix=i[sel]
        X=recover(Y[sel],I[ix],f)
        h=mono(X,I[ix]);y=spectral_matrices(X,L[ix])[1]
        err=error(y,h,nom,goal,kind)
        keep0=(err<1.e-6)&np.isfinite(err)
    X=X[keep0];sel=sel[keep0];ix=ix[keep0]
    slotv=np.where(X[:,0]>=0.,10,0).astype(np.int32)if slot<0 else np.full(len(ix),slot,np.int32)
    R=assess0(X,I[ix],slotv,2,4);alive=R[:,0]<1.e8
    stats=np.array([len(I),len(i),sum(ok),sum(np.bincount(i[ok],minlength=len(I))>1),len(X),alive.sum(),
         sum(alive&(R[:,2]>-1.e-7)),sum(R[:,0]<.005),sum(alive&(R[:,1]<.0043))],int)
    meta=np.column_stack([ids[ix],Y[sel,3:5],j[sel],err[keep0],P[ix],Y[sel,9]])
    return keep((X,I[ix],slotv,np.full(len(ix),group),R,meta),cap),stats
def run(tag='d5_rankA',keys='d5_bestApex,mix2',sample='14000',cap='64',seed='19721',
        methods='fixed|baseline,fixed|ast,fixed|pet,fixed|sum,fixed|fc:x,fixed|fc:y,fixed|all,fixed|all|cal,power|all,height|all,prism|all,color|all,slope|all,reduced|all',
        slot='-1',exclude='1',order='0'):
    prev=charts.grid
    try:
        charts.grid=grid
        charts.run(tag,keys,sample,cap,seed,methods,slot,exclude,order)
    finally:charts.grid=prev
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
