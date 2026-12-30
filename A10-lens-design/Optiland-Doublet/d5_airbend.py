"""Match the signed transverse direction change of the middle air space.
Invariants are defined at fixed air-line coordinates, not at a fixed input
pupil. Re-aim each physical design before scoring. Supports real wavelengths
and virtual sources whose middle interval is air.
"""
from d5_airchart import *
def direction(P,X,c,n):
    # Transform including direct 3D vertex-connected sphere intersection.
    ez=np.array([0.,0.,1.])
    z=P@P;W=ez-c*X;h=W@P
    a=X[2]-.5*c*(X@X)
    t=-2*a/(h+np.sqrt(h*h+2*c*a*z))
    Y=X+t*P;N=ez-c*Y;d=P@N
    assert abs(N@N-1.)<1.e-10 and d>0. and N[2]>0.
    P=P+(np.sqrt(n*n-z+d*d)-d)*N
    assert abs(P@P-n*n)<1.e-11 and P[2]>0.
    return P,Y,N
def bend(n,S):
    return (1.-1./n**2)/(np.sqrt(1.-S/n**2)+np.sqrt(1.-S)/n)
def witness(x,L,r=.93,deg=3.,az=55.,color=1,sphere=False):
    f=x[8]+100.;n,m=L[:,color]
    c=x[:3]*(f*.01);t=x[3:6]*(10./f)
    theta=deg*np.pi/180.;a=az*np.pi/180.
    X=6.25*r/f*np.array([np.sin(a),np.cos(a),0.])
    P=np.array([0.,np.sin(theta),np.cos(theta)])
    if sphere:X[2]=c[0]*(X@X)/(1.+np.sqrt(1.-c[0]**2*(X@X)))
    ez=np.array([0.,0.,1.])
    p,C,N1=direction(P,X,c[0],n)
    V,Y,N2=direction(p,C-t[0]*ez,c[1],1.)
    q,Z,N3=direction(V,Y-t[1]*ez,c[2],m)
    def perp(v):return v-(v@V)*V
    a,b,y=map(perp,[N2,ez,N3])
    la=c[2]/c[1];de=1.-la+t[1]*c[2]
    W=perp(q/m-p/n)
    e0=np.linalg.norm(y-la*a-de*b)
    test=bend(m,y@y)*y-bend(n,a@a)*a
    err=np.linalg.norm(W-test)
    assert e0<1.e-11 and err<1.e-11
    return dict(t=float(a@a),p=float(a@b),h=float(b@b),u=float(y@y),r=r,field=deg,az=az,k=color,
        W=W.tolist(),a=a.tolist(),b=b.tolist(),x2=Y.tolist(),V=V.tolist(),
        dot=float(V@N3),det=float((a@a)*(b@b)-(a@b)**2),e0=float(e0),err=float(err))
def airsource(key,slot=10):
    x,L,side,t,score=seeds(key)
    assert t==1.
    y=chart_forward(x,L)[0]
    return dict(key=key,x=x,L=L,score=score,chart=y,f=x[8]+100.,slot=slot)
def sample(d,meth):
    if meth=='small':return dict(t=0.,p=0.,h=0.,u=0.,k=1)
    w=dict(middle=(.66,1.5,74.,1),edge=(.92,3.,33.,1),back=(.96,3.,158.,1),
            skew=(.88,3.,87.,1),blue=(.88,3.,33.,0),red=(.88,3.,33.,2),
            core=(.85,0.,90.,1),mid=(.52,3.,65.,1),outer=(.999,3.,13.,1))
    a=w[meth]if meth in w else list(map(float,meth.split('/')))
    return witness(d['x'],d['L'],a[0],a[1],a[2],int(a[3]),d['slot']==0)
def mapbend(d,L,obs,scale=1.,gain=1.,weight=1.):
    # A scaled invariant pair (scale*a, b) is optional. The same scale
    # multiplies the two paraxial incidence coordinates K,L.
    k=obs['k'];n0,m0=d['L'][:,k]
    n,m=L[:,:,k].T
    K,R,la,de,Z,U=d['chart']
    f3=bend(m0,obs['u']);f2=bend(n0,obs['t'])
    x=weight*(la*f3-f2)+scale*bend(n,scale**2*obs['t'])
    y=weight*de*f3
    t=x*x*obs['t']+2.*x*y*obs['p']+y*y*obs['h']
    with np.errstate(invalid='ignore'):
        z=np.sqrt(1.-t)
        r=m/np.sqrt((m-1.)**2+2*m*t/(1.+z))
    good=(t<1.)&(m*z>1.)
    r=np.where(good,r,np.nan)
    ln=r*x/scale;dn=r*y
    ones=np.ones_like(m)
    return np.column_stack((ones*K*scale,ones*R*scale,la+gain*(ln-la),de+gain*(dn-de),ones*Z,ones*U))
def aim(d,L,method):
    kind,*nums=method.split(':')
    p=float(nums[0])if nums else 1.;q=float(nums[1])if len(nums)>1 else 0.
    w=float(nums[2])if len(nums)>2 else 1.
    if kind in ('fixed','zero'):
        row=np.tile(d['chart'],(len(L),1))
        if kind=='zero':row[:,4:]=0.
    else:
        obs=sample(d,kind)
        n0=d['L'][0,1];n=L[:,0,1]
        a=((1.-1./n0)/(1.-1./n))**q
        row=mapbend(d,L,obs,a,p,w)
    return row
def test(tag='d5_airmatch',num='20000'):
    d=airsource('d5_bestApex');I=pairs(1)
    I=I[np.random.default_rng(6412).choice(len(I),int(num),replace=False)]
    L=np.concatenate((d['L'][None],G[I]))
    stats=[]
    for kind in ['small','middle','edge','back','skew','blue','red','outer']:
        obs=sample(d,kind);k=obs['k']
        T=mapbend(d,L,obs)
        assert np.max(abs(T[0]-d['chart']))<1.e-12
        n,m=L[:,:,k].T
        la,de=T[:,2:4].T
        u=obs['t']*la**2+2*obs['p']*la*de+obs['h']*de**2
        ok=np.isfinite(la)&(u<1.)
        A,B=d['chart'][2:4]
        a=la[ok]*bend(m[ok],u[ok])-bend(n[ok],obs['t'])
        b=de[ok]*bend(m[ok],u[ok])
        nv,mv=d['L'][:,k]
        err=max(abs(a-A*bend(mv,obs['u'])+bend(nv,obs['t'])).max(),abs(b-B*bend(mv,obs['u'])).max())
        assert err<2.e-12
        shape,r=inverse_chart(T,L)
        ok=ok&np.isfinite(shape).all(1)&(abs(shape[:,-1])>1.e-6)
        with np.errstate(all='ignore'):
            live=viable(shape[1:],I,d['f'])&ok[1:]
        z=recover(shape[1:][live],I[live],d['f'])
        q=chart_forward(z,G[I[live]])
        acc=float(np.max(abs(q-T[1:][live]),initial=0.))
        assert acc<1.e-7
        row=dict(kind=kind,witness=obs,total=len(I),regular=int(ok.sum()),viable=len(z),
               e0=float(err),inversion_error=acc)
        print(kind,row['regular'],len(z),err,acc,flush=True);stats.append(row)
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(seed=6412,results=stats),indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
