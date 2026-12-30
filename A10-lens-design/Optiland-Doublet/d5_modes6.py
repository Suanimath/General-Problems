"""Eight classical-mode readings in six signed height coordinates.
Only monomial divisions, no sequential subtraction of the exit powers.
The guide vector is never the final ray score."""
from d5_shear import *
def gaussian(u,H,T,W,K,A,n,m):
    x=(H-u)/T;z=(u*A-W)/K
    v=(1.+T)*u/H;D=(1.+T)*W/H-1.
    y=(u+z*D)/W
    v4=(W-K-A*D)/(W*A)
    return x,z,v,D,y,v4
def terms6(u,H,T,W,K,A,n,m):
    x,z,v,D,y,v4=gaussian(u,H,T,W,K,A,n,m)
    w1=-x/(n*n)
    w2=H/u*(x/(n*n)-u)
    w3=W/u*(u-z/(m*m))
    w4=A*(z/(m*m)+1.)
    a1=-x/(n-1.);a2=(n*u-x)/(n-1.)
    a3=(m*u-z)/(m-1.);a4=-(m+z)/(m-1.)
    b2=(n*v-1.)/(n-1.);b3=(m*v-y)/(m-1.);b4=(m*v4-y)/(m-1.)
    S=w1*a1*a1+w2*a2*a2+w3*a3*a3+w4*a4*a4
    Q=w1*a1+w2*a2*b2+w3*a3*b3+w4*a4*b4
    E=w1+w2*b2*b2+w3*b3*b3+w4*b4*b4
    P=(-x-u*(u-x)/H)/n+(u*(u-z)/W+(1.+z)/A)/m
    return S,Q,E,P
def rows6(u,H,T,W,K,A,n,m,N,M):
    # The complete row at the d Gaussian image for arbitrary N and M.
    # Relative colour variables are formed before arithmetic with powers.
    x,z,v,D,y,v4=gaussian(u,H,T,W,K,A,n,m)
    a=(N-1.)/(n-1.);be=(N-n)/(N*(n-1.))
    r=(M-1.)/(m-1.);gam=(m-M)/(m-1.)
    h=H/u;g=(W-H)/(u*u)
    hn=h+be*(h-1.);bn=(n/N)*T/u
    pn=a*(u+be*x*(v-1.));vn=v+be*(v-1.)
    ell=(m+z)*K/u
    delta=(u-z)*(m+z)*K/W
    e=1.+u-r*delta/M
    def read(a0,b0):
        return (h*b0-u*a0)+gam*(e*(a0+g*b0)+ell*b0/M)
    return read(hn,pn),read(bn,vn)
def amplitudes6(Y,L,f,goal,nom):
    # Both Y of shape (batch,6) and (batch,points,6).
    g=np.moveaxis(Y[...,:6],-1,0)
    args=(len(L),)+(1,)*(Y.ndim-2)
    n=L[:,0,1].reshape(args);m=L[:,1,1].reshape(args)
    S,Q,E,P=terms6(*g,n,m)
    target=np.broadcast_to(goal,(len(L),4))
    s,q,e,p=[r-v.reshape(args)for r,v in zip((S,Q,E,P),target.T)]
    F=np.broadcast_to(f,(len(L),)).reshape(args)
    color=np.broadcast_to(nom,(len(L),3,2))
    # d is at 0,1 by construction.
    sp=[]
    for w in [0,2]:
        N=L[:,0,w].reshape(args);M=L[:,1,w].reshape(args)
        B,D=rows6(*g,n,m,N,M)
        sp.append((B-color[:,w,0].reshape(args),F*(D-color[:,w,1].reshape(args))))
    r=sp[0];b=sp[1]
    return coef*np.stack([-s/(2.*F*F),-q/(2.*F),-e-.5*p,-e,
            (r[0]-b[0])/np.sqrt(2.),(r[0]+b[0])/np.sqrt(6.),
            (r[1]-b[1])/np.sqrt(2.),(r[1]+b[1])/np.sqrt(6.)],axis=-1)
lo6=np.array([-2,-2,-3,-2,-3,-1])
hi6=np.array([3,4,2,4,2,4])
def expanded(Y,L,f,goal,nom,axis,num=8):
    # Divide by the nonzero reference coordinate. The scaled variable
    # is positive over the entire regular component.
    assert num>hi6[axis]-lo6[axis]
    step=np.exp(2.j*np.pi*np.arange(num)/num)
    y=np.broadcast_to(Y[:,None,:],(len(Y),num,Y.shape[1])).astype(complex)
    y[:,:,axis]*=step[None,:]
    p=amplitudes6(y,L,f,goal,nom)
    d=np.fft.fft(p,axis=1)/num
    select=np.arange(lo6[axis],hi6[axis]+1)%num
    omitted=np.setdiff1d(np.arange(num),select)
    defect=np.maximum(abs(d[:,omitted]).max((1,2)),abs(d[:,select].imag).max((1,2)))/(1.+abs(d).max((1,2)))
    return d[:,select].real.transpose(0,2,1),defect
def eval6(co,x,low):
    p=co[:,:,-1]
    for j in range(co.shape[2]-2,-1,-1):
        p=co[:,:,j]+x[:,None]*p
    return p*x[:,None]**int(low)
def derivative6(co,axis):
    P=conv(co,co)
    return P*(2*lo6[axis]+np.arange(P.shape[1]))
def validate3(tag='d5_modes6',num='16000'):
    X,I=archived(int(num));L=G[I]
    Y=encode(X,L);u,H,T,W,K,A,p=Y.T
    f=X[:,8]+100.
    goal,nom=targets(srcdata('d5_bestApex'),'match')
    truth=fd.forward(X,I)-np.vstack([goal8(goal,nom,a)for a in f])
    model=amplitudes6(Y,L,f,goal,nom)
    err=np.max(abs(truth-model)/(1.+abs(truth)),1)
    good=(np.min(abs(Y[:,:6]),axis=1)>1.e-4)&(np.max(abs(Y[:,:6]),axis=1)<30.)
    sel=np.flatnonzero(good)
    quant=[.5,.99,.999,1.]
    print('forward',np.quantile(err,quant),err[0],len(sel),np.quantile(err[sel],quant),flush=True)
    cfg=dict(total=len(X),regular=len(sel),forward=np.quantile(err,quant).tolist(),filtered=np.quantile(err[sel],quant).tolist(),axes=[])
    assert np.quantile(err[sel],.99)<1.e-8 and err[0]<1.e-9
    rng=np.random.default_rng(19722)
    for i,axis in enumerate('uHTWKA'):
        a,b,F=Y[sel].copy(),L[sel],f[sel]
        co,d=expanded(a,b,F,goal,nom,i)
        factors=np.exp(rng.uniform(-.3,.3,len(sel)))
        y=a.copy();y[:,i]*=factors
        val=amplitudes6(y,b,F,goal,nom)
        alt=eval6(co,factors,lo6[i])
        er=np.max(abs(val-alt)/(1.+abs(val)),1)
        p=derivative6(co,i)
        q=dotpoly(p,factors)*factors**(2*lo6[i])
        y=y.astype(complex);y[:,i]*=1.+1.e-20j
        v=amplitudes6(y,b,F,goal,nom)
        de=np.sum(v*v,1).imag/1.e-20
        diff=abs(q-de)/(1.+abs(de))
        rep=dict(axis=axis,error=np.quantile(er,quant).tolist(),outside=float(d.max()),derivative=np.quantile(diff,quant).tolist())
        print(axis,d.max(),rep['error'][1:],rep['derivative'][1:],flush=True)
        assert rep['error'][1]<1.e-7 and d.max()<1.e-7
        cfg['axes'].append(rep)
    Path('runs/'+tag+'.json').write_text(json.dumps(cfg,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
