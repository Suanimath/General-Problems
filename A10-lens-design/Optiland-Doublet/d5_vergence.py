"""Project the scale-thickness search onto a single rational curve
of fixed *difference of reciprocal back focal lengths*. This is the
F-d-C matrix condition, not a first derivative in Abbe number.
Direct scores require full pupil and mechanical testing.
"""
from d5_stripopt import *
def num(pre,v):
    h,U,B,Z,T,r=pre
    A=B+T*np.asarray(v).reshape(-1,1)
    # In p_i/A_i = r_i/A + C*(r_i*Zd/A - Z_i/A_i) the
    # coefficient of C has signed numerator d_i = r_i*Zd*A_i-Z_i*A.
    d=r*Z[:,1:2]*A-Z*A[:,1:2]
    return A,d
def deriv(pre,C,v):
    # Exact derivatives of the axial intercept difference divided by f.
    h,U,B,Z,T,r=pre
    A,d=num(pre,v);a=A[:,1:2];c=np.asarray(C).reshape(-1,1)
    Z0=Z[:,1:2]
    P0=r*(1.+c*Z0)
    F=P0*A-c*Z*a
    dx=-a*A*d/F**2
    dy=(Z0*P0*A**2-c*Z*T*a**2)/F**2
    return dx[:,0]-dx[:,2],dy[:,0]-dy[:,2]
def omega(pre,C,v):
    A,P=read_power(pre,C,v)
    return P[:,0]/A[:,0]-P[:,2]/A[:,2]
def inverse_scale(pre,v,delta=0.):
    h,U,B,Z,T,r=pre
    A,d=num(pre,v)
    a=A[:,1];b=A[:,0];c=A[:,2]
    N=(a*np.asarray(delta)-(r[:,0]-r[:,2]))*b*c
    # rF*Z0*AF*AC-rC*Z0*AC*AF - A*(ZF*AC-ZC*AF)
    D=d[:,0]*c-d[:,2]*b
    return N/D
def quadratic(pre,delta=0.):
    h,U,B,Z,T,r=pre
    A=np.stack([B,T],axis=2);a=A[:,1];b=A[:,0];c=A[:,2]
    s=np.column_stack([r[:,0]-r[:,2],np.zeros(len(B))])
    w=a*np.broadcast_to(delta,(len(B),))[:,None]-s
    N=mul(w,b,c)
    D=add(mul(Z[:,1]*(r[:,0]-r[:,2]),b,c),mul(a,add(mul(Z[:,2],b),-mul(Z[:,0],c))))
    return N,D
def classify(pre,lo,hi):
    with np.errstate(divide='ignore',invalid='ignore'):
        A0,d0=num(pre,lo);A1,d1=num(pre,hi)
        nozero=(A0*A1>0.).all(1)&(d0[:,0]*d1[:,0]>0.)&(d0[:,2]*d1[:,2]>0.)
        order=(d0[:,0]*d0[:,2]*A0[:,0]*A0[:,2]<0.)
        inc=(A0[:,1]*d0[:,0]*A0[:,0]<0.)
    return np.stack([nozero,nozero&order,nozero&order&inc,nozero&order&~inc],1)
def check(tag='d5_vergA',num0='16000'):
    X,I=archived(int(num0));L=G[I];R=normalized(X)
    f=100.+X[:,8];C=X[:,1]*.01*f;v=C*10.*X[:,5]/(L[:,1,1]*f)
    valid=(abs(C)>.05)&(abs(C)<32.)&np.all(np.isfinite(R),axis=1)&(np.max(abs(R),1)<100.)
    X,I,L,f,C,v,R=[p[valid]for p in [X,I,L,f,C,v,R]]
    pre=prepare(L,R);A,P=independent_cv(L,R,C,v)
    assert np.min(abs(A))>0.
    omega0=P[:,0]/A[:,0]-P[:,2]/A[:,2]
    h,U,B,Z,T,r=pre
    d0,d1=deriv(pre,C,v)
    def ref(c,w):return fc_value(*independent_cv(L,R,c,w),1.)
    dc=ref(C+1.e-20j,v).imag*1.e20
    dv=ref(C,v+1.e-20j).imag*1.e20
    q0=inverse_scale(pre,v,omega0)
    N,D=quadratic(pre,omega0)
    q1=dotpoly(N,v)/dotpoly(D,v)
    fixed=inverse_scale(pre,v,0.)
    qv=omega(pre,fixed,v)
    stats=dict(rows=len(I),reference=dict(omega=float(omega0[0]),dc=float(dc[0]),dv=float(dv[0]),achromat=float(fixed[0]),C=float(C[0]),v=float(v[0])))
    for key,u,y in [('omega',omega(pre,C,v),omega0),('scale',q0,C),('coef',q1,C),('target',qv,0.),('dc',dc,d0),('dv',dv,d1)]:
        err=abs(u-y)/(1.+abs(y))
        stats[key]=np.quantile(err,[.5,.99,.999,1.]).tolist()
        print(key,stats[key],flush=True)
        assert stats[key][1]<1.e-7
    info=json.loads(Path('runs/d5_compactShape.json').read_text())
    ff=Path('runs/d5_compactShape.npz')
    assert hashlib.sha256(ff.read_bytes()).hexdigest()==info['archive']
    F=np.load(ff);cat=pairs(1)
    assert np.array_equal(F['ids'],np.arange(len(cat)))
    vmax=F['vmax'];T=np.asarray(info['target'])
    cert=[];hist=[];whole=[]
    for i in range(0,len(cat),16384):
        s=slice(i,i+16384);pre=prepare(G[cat[s]],T);v1=vmax[s]
        b=classify(pre,0.,v1)
        a=classify(pre,0.,np.minimum(v1,2.5))
        active=classify(pre,v[0],v[0])
        whole.append(b.sum(0));hist.append(a.sum(0));cert.append(active.sum(0))
    stats.update(allV=np.sum(whole,0).tolist(),until2p5=np.sum(hist,0).tolist(),
     fixedV=np.sum(cert,0).tolist(),columns=['no_zero','opposite','increasing','decreasing'],counts=len(cat))
    print('nominal sign trend',stats['allV'],stats['until2p5'],stats['fixedV'],stats['reference'],flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
