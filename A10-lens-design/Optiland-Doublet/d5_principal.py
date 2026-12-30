"""Inverse at fixed shape using last-face height and actual optical power.
All spectra are taken at F/d/C. Unlike d5_homog, the desired chief height
is linked to the actual common chromatic focus, not the d Gaussian sensor.
"""
from d5_sagfit import *
def exposure(x,L):
    a,b,p=spectral_matrices(x,L,sensor=0.)
    return b[:,:,0],-p[:,:,0]
def before(L,g):
    # The unknowns are v=t2*c2/m_d, t=c4/c2, q=1/(f*c2).
    R,H,la,W=g.T[:,:,None]
    N,M=L[:,0],L[:,1];m=M[:,1:2]
    p=-(N-1.)*R
    h=1.+p*H/N;u=p+(N-1.)*h
    b=h+W*u;z=u-(M-1.)*la*b
    return b,z,m*z/M,M-1.,u
def ratio_weights(H,P,method):
    n=len(H)
    sel={'fc':(0,2),'fd':(0,1),'dc':(1,2)}
    kind,_,filters=method.partition(':')
    h,p=filters.split('+')if '+'in filters else (filters or 'fc',filters or 'fc')
    a,b=sel[h];c,d=sel[p]
    U=np.zeros((n,3));V=np.zeros_like(U)
    U[:,a]=1.;U[:,b]=-1.;V[:,c]=1.;V[:,d]=-1.
    A=np.zeros(n);D=np.zeros(n)
    if kind in ('same','equal_height','equal_power'):
        if kind!='equal_height':U[:,b]=-H[:,a]/H[:,b]
        if kind!='equal_power':V[:,d]=-P[:,c]/P[:,d]
    elif kind=='diff':
        A=H[:,a]-H[:,b];D=P[:,c]-P[:,d]
    elif kind=='achrom':pass
    else:raise ValueError(method)
    return U,V,A,D
def ident(L,g,H,P,method='same'):
    B,Z,D,J,u=before(L,g)
    H,P=[np.broadcast_to(x,(len(L),3)) for x in (H,P)]
    dot=lambda a,b:np.sum(a*b,axis=-1)
    with np.errstate(all='ignore'):
        if method in ('power','powerzero'):
            p=P[:,::2] if method=='power'else np.ones_like(P[:,::2])
            a=(J*B)[:,::2]-p*(J*B)[:,1:2]
            b=(J*D)[:,::2]-p*(J*D)[:,1:2]
            c=-Z[:,::2]+p*Z[:,1:2]
            det=a[:,0]*b[:,1]-a[:,1]*b[:,0]
            t=(c[:,0]*b[:,1]-c[:,1]*b[:,0])/det
            v=(a[:,0]*c[:,1]-a[:,1]*c[:,0])/(det*t)
        else:
            X,Y,k,p=ratio_weights(H,P,method)
            v=(k-dot(X,B))/dot(X,D)
            A=B+v[:,None]*D
            Y[:,1]-=p
            det=dot(Y,J*A)
            t=-dot(Y,Z)/det
        A=B+v[:,None]*D
        R=-(Z+J*A*t[:,None])
        q=R[:,1]
        return v,t,q,A,R/q[:,None],det
def physical(L,g,v,t,q):
    # No elimination by division by m+z. Set all four curvatures explicitly.
    B,Z,D,J,u=before(L,g)
    n=L[:,0,1];R,H,la,W=g.T
    return np.column_stack((H*q/n,W*q,v*q,Z[:,1]/q,B[:,1]+v*D[:,1],
              R/q,1./q,la/q,t/q,t))
def targets(d):
    return [x[0]for x in exposure(d['x'],d['L'])]
def residual_match(h,u,a,p,policy):
    if policy=='power':return abs(u-p).max(1)
    if policy=='powerzero':return abs(u-1.).max(1)
    H,P=[np.broadcast_to(z,h.shape)for z in (a,p)]
    X,Y,k,d=ratio_weights(H,P,policy)
    return np.maximum(abs(np.sum(h*X,axis=1)-k),abs(np.sum(u*Y,axis=1)-d))
def grid(d,I,ids,method,group,cap,slot=-1):
    style,spec=method.split('|')
    if spec=='baseline':
        a,stat=size.grid(d,I,ids,style,group,cap,slot)
        return (*a[:-1],np.column_stack((a[-1],np.zeros(len(a[0]))))),stat
    L=G[I]
    g=geometry(d,L,style,ids)
    a,p=targets(d)
    with np.errstate(all='ignore'):
        v,t,q,H,P,det=ident(L,g,a,p,spec)
        Y=physical(L,g,v,t,q)
        mask=viable(Y,I,d['f'])&np.isfinite(Y).all(1)&(abs(Y[:,4])>1.e-9)
        sel=np.where(mask)[0]
        X=recover(Y[sel],I[sel],d['f'])
        h,u=exposure(X,L[sel])
        res=residual_match(h,u,a,p,spec)
        ok=(res<1.e-6)&np.isfinite(res)
    X=X[ok];ix=sel[ok]
    slotv=np.where(X[:,0]>=0.,10,0).astype(np.int32) if slot<0 else np.full(len(ix),slot,np.int32)
    R=assess0(X,I[ix],slotv,2,4);alive=R[:,0]<1.e8
    stat=np.array([len(I),np.isfinite(Y).all(1).sum(),len(sel),0,len(ix),alive.sum(),
         sum(alive&(R[:,2]>-1.e-7)),sum(R[:,0]<.005),sum(alive&(R[:,1]<.0043))],int)
    meta=np.column_stack([ids[ix],g[ix,2:],det[ix],res[ok],g[ix,:2],v[ix],t[ix]])
    return keep((X,I[ix],slotv,np.full(len(ix),group),R,meta),cap),stat
def run(tag='d5_prinA',keys='d5_bestApex,mix2',sample='10000',cap='56',seed='23017',
        modes='fixed|baseline,fixed|same,fixed|achrom,fixed|same:fd,fixed|same:dc,fixed|diff,fixed|equal_height,fixed|equal_power,fixed|power,air|same,lens|same,power|same',slot='-1',exclude='1',order='0'):
    prev=charts.grid
    try:
        charts.grid=grid
        charts.run(tag,keys,sample,cap,seed,modes,slot,exclude,order)
    finally:charts.grid=prev
def check(tag='d5_principal',num='20000'):
    X,I,_,_=pools();mask=np.flatnonzero((abs(X[:,1])>.05)&(X[:,3]>0.)&(X[:,5]>0.))
    keys=np.random.default_rng(68222).choice(mask,min(len(mask),int(num)),replace=False)
    z,i,s=load('d5_bestApex')
    x=np.vstack([z,X[keys]]);I=np.vstack([i,I[keys]]);L=G[I];f=100.+x[:,-1]
    geom=normalized(x)
    h,p=exposure(x,L)
    goal=dict(height=h[0].tolist(),power=p[0].tolist(),rear_focus=(h[0]/p[0]*f[0]).tolist(),
        focal_length=(f[0]/p[0]).tolist())
    rows=[]
    for spec in ['same','same:fd','same:dc','same:fd+dc','diff','power']:
        v,t,q,A,R,det=ident(L,geom,h,p,spec)
        y=physical(L,geom,v,t,q);a=recover(y,I,f)
        err=np.max(abs(x[:,:6]-a[:,:6])/(1.+abs(x[:,:6])),axis=1)
        zz=np.quantile(err,[.5,.9,.99,1.])
        res=np.max(abs(np.column_stack((h-A,p-R))),axis=1)
        print(spec,zz,err[0],sum(err<1.e-7),flush=True)
        assert err[0]<1.e-7 and zz[2]<1.e-5
        rows.append(dict(kind=spec,summary=zz.tolist(),ok=int(sum(err<1.e-7)),anchor=float(err[0]),response=float(np.quantile(res,.999))))
    v,t,q,A,R,det=ident(L,geom,h,p,'achrom')
    a=recover(physical(L,geom,v,t,q),I,f)
    H,P=exposure(a,L);foc=H/P
    sel=np.isfinite(foc).all(1)&(np.max(abs(a),1)<50.)&(np.min(abs(P),1)>.02)
    e=np.max(abs(np.column_stack(((H[:,0]-H[:,2]),(P[:,0]-P[:,2]),foc[:,0]-foc[:,2]))[sel]),axis=0)
    print('same image',sel.sum(),e,flush=True)
    assert max(e)<1.e-6
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(seed=68222,count=len(x),goal=goal,probes=rows,achrom_count=int(sel.sum()),
        achrom=e.tolist()),indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
