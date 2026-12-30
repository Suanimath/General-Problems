"""Exact affine rear readout for any number of refractive-index samples.
With F-C alignment the remaining gap g is the single free variable.
"""
from d5_rowslinear import *
def columns(L,P,nom):
    N,M=L[:,0],L[:,1]
    c1,c2,t=P.T
    n,m=L[:,:,1].T
    d=-(n-1.)*c1;h=1.+d*t;u=d+(n-1.)*c2*h
    hs=t[:,None]*n[:,None]/N
    w=-(N-1.)*c1[:,None]
    H=np.stack([1.+w*hs,hs],2)
    U=np.stack([w,np.ones_like(w)],2)+(N-1.)[:,:,None]*c2[:,None,None]*H
    r=((M-1.)/(m[:,None]-1.))[:,:,None];v=M[:,:,None]
    gamma=(m[:,None,None]-v)/(m[:,None,None]-1.)
    B=(1.-r*(1.+u[:,None,None]))*H+h[:,None,None]*U
    A=np.stack([-r*H/v,U,U/v],axis=-1)*gamma[:,:,:,None]
    return A,B-np.broadcast_to(nom,B.shape)
def unpack(X,I):
    X=np.atleast_2d(X);L=G[np.atleast_2d(I)];f=X[:,8]+100.
    Y=physical(X,L);u=Y[:,1];p=Y[:,4]
    m=L[:,1,1]
    z=spectral_matrices(X,L)[0][:,1]
    g=X[:,4]*10./f;k=X[:,5]*10./(m*f)
    return np.column_stack([p,g*(1.+u-p/(m-1.)),(m+z)*k+g*p/(m-1.)])
def pairsolve(M,y):
    a,b=M[:,0,0],M[:,0,1];c,d=M[:,1,0],M[:,1,1]
    det=a*d-b*c
    return np.stack([d[:,None]*y[:,0,:]-b[:,None]*y[:,1,:],
        a[:,None]*y[:,1,:]-c[:,None]*y[:,0,:]],1)/det[:,None,None]
def equations(A,b,mode='fc'):
    if mode=='min':
        w=(colors@A.reshape(len(A),3,6)).reshape(len(A),2,2,3)
        w=w*np.array([1.,.7])[None,:,None,None]
        Q=w.reshape(len(w),4,3);v=(colors@b*np.array([1.,.7])[None,:,None]).reshape(len(b),4)
        base=Q[:,:,[0,2]].transpose(0,2,1)
        return base@Q,(base@v[:,:,None])[:,:,0]
    u,v=mode.split('+')if '+'in mode else (mode,mode)
    a=[np.asarray(FC_WEIGHTS[k])for k in (u,v)]
    return np.einsum('ij,njik->nik',a,A),np.einsum('ij,nji->ni',a,b)
def line(A,b,mode='fc'):
    M,v=equations(A,b,mode)
    C=pairsolve(M[:,:,[0,2]],-np.stack([v,M[:,:,1]],axis=2))
    return C.reshape(-1,4)
def coords(L,P,aff,g):
    c1,c2,t=P.T
    n,m=L[:,:,1].T
    h=1.-(n-1.)*c1*t;u=(n-1.)*(c2*h-c1)
    d0,d1,l0,l1=aff.T
    p0=1.+u-d0/(m-1.)
    G=g*p0/(1.+d1*g/(m-1.))
    return np.column_stack([d0+d1*G,G,l0+l1*G])
def back(L,P,T):
    c1,c2,t=P.T
    n,m=L[:,:,1].T
    h=1.-(n-1.)*c1*t;u=(n-1.)*(c2*h-c1)
    d,G0,l=T.T
    g=G0/(1.+u-d/(m-1.))
    ell=l-g*d/(m-1.)
    c=d/ell;B=h+g*u
    z=u-c*B;k=ell/(m+z)
    A=B+k*z;c3=c/(m-1.);c4=-(1.+z)/(A*(m-1.))
    return np.column_stack([t,g,k,z,A,c1,c2,c3,c4,B])
def polyline(L,P,aff,goal):
    n,m,h,u,v,S,Q,E,Pet=inputs(L,P).T
    s,q,e,p=np.broadcast_to(goal,(len(P),4)).T
    d0,d1,l0,l1=aff.T
    p0=1.+u-d0/(m-1.)
    o=np.ones(len(m));nil=np.zeros_like(o)
    g=np.column_stack([nil,o])
    a=np.column_stack([o,d1/(m-1.)]);d=np.column_stack([d0,d1*(1.+u)])
    B=np.column_stack([h,u]);V=add(mul(l0,a),mul(l1*p0,g),-mul(1./(m-1.),g,d))
    Z=add(mul(u,V),-mul(d,B))
    M=add(mul(m,V),Z);M2=add(mul(m*m,V),Z)
    N=add(mul(a,B,M),mul(Z,V))
    # z=Z/V, ell=V/a, A=N/(a*M)
    inv=1./(m*m*(m-1.)**2)
    Hz=mul(inv,M,M2)
    C=add(mul(m**4*(1.+u**3),V,V),mul(m*m*(2.*m+1.)*(1.-u*u),V,Z),
             mul((m*m+2.*m)*(1.+u),Z,Z))
    C=mul(inv,C)
    Ta=add(mul(m**3*(1.+u**3),V,V),mul(m*(m*m+m+1.)*(1.-u*u),V,Z),
             mul((m*m+m+1.)*(1.+u),Z,Z))
    Ta=mul(inv,Ta)
    den=mul(a,V,V)
    Sn=add(mul(a,B,C),mul(Z,Hz))
    Rn=add(mul(-(m-1.)*p0,Hz),-mul(a,Ta))
    # Avoid dividing by u. The determinant v*B-u*(t+v*g)=1
    # gives the second Seidel component even when the gap is afocal.
    chief=np.column_stack([P[:,2],v])
    difference=mul((m-1.)*inv,a,V,add(mul(m**3*(u*u-1.),V),-mul(m*(m+1.)*(u+1.),Z)))
    qn=add(mul(a,chief,C),mul(Hz,add(mul(v,V),-mul(chief,d))),difference)
    # delta=d/a. Only the first term in this numerator takes a.
    Pn=mul(1./m,add(mul(1.+u,a,M),mul(d,Z)))
    return dict(s=add(Sn,mul(S-s,den)),q=add(qn,mul(Q-q,den)),p=add(Pn,mul(Pet-p,N)),
         r=add(Rn,mul(v*(s-S)-u*(q-Q),den)),den=den,N=N,Sn=Sn,Rn=Rn,Pn=Pn,V=V,Z=Z,A=a,D=d,B=B,M=M,M2=M2,Ta=Ta,C=C)
def solve_line(L,P,goal,nom,kind='s',mode='fc',limit=8.):
    A,b=columns(L,P,nom)
    T=line(A,b,mode)
    info=polyline(L,P,T,goal)
    eq=info[kind]
    ii=np.flatnonzero(np.isfinite(eq).all(1))
    i,j,g=proots(eq[ii],-1.e-8,limit);i=ii[i]
    coord=coords(L[i],P[i],T[i],g)
    y=back(L[i],P[i],coord)
    return i,j,y,T
def verify(tag='d5_backLine',num='16000'):
    X,I=archived(int(num));L=G[I];f=X[:,8]+100.
    g=X[:,4]*10./f
    P=lens1(X,L);target=mono(X,I);nom=spectral_matrices(X,L)[1]
    A,b=columns(L,P,nom);Y=unpack(X,I)
    M0=np.einsum('njik,nk->nji',A,Y)+b
    scale=np.max(abs(M0)/(1.+abs(nom)),axis=(1,2))
    T=line(A,b);obs=coords(L,P,T,g)
    err=np.max(abs(obs-Y)/(1.+abs(Y)),axis=1)
    print('linear',np.max(scale),np.quantile(err,[.5,.99,1.]),flush=True)
    info=polyline(L,P,T,target)
    result=dict(seed=338751,trials=len(L),formula=float(scale.max()),recovered=np.quantile(err,[.5,.99,1.]).tolist(),
        checks=[],arms=[])
    for kind in ('s','q','r','p'):
        den=info['N'] if kind=='p' else info['den']
        error=abs(dotpoly(info[kind],g)/dotpoly(den,g))
        v=abs(dotpoly(info[kind],g))/(1.+dotpoly(abs(info[kind]),abs(g)))
        print(kind,info[kind].shape,np.quantile(error,[.5,.99,1.]),'rel',v.max(),flush=True)
        result['checks'].append(dict(mode=kind,degree=info[kind].shape[1]-1,quantiles=np.quantile(error,[.5,.99,1.]).tolist(),normalized=float(v.max())))
        assert np.quantile(error,.99)<1.e-6 and scale.max()<1.e-7
        with np.errstate(all='ignore'):
            i,j,y,_=solve_line(L,P,target,nom,kind)
            x=recover(y,I[i],f[i])
            dif=np.nan_to_num(np.max(abs(x[:,:6]-X[i,:6])/(1.+abs(X[i,:6])),axis=1),nan=1.e50,posinf=1.e50)
            val=np.full(len(X),1.e50);np.minimum.at(val,i,dif)
        qq=np.quantile(val,[.5,.99,.999,1.])
        print(kind,len(i),sum(val<1.e-7),qq,val[0],flush=True)
        assert val[0]<1.e-7 and qq[0]<1.e-7
        result['arms'].append(dict(mode=kind,roots=len(i),passing=int(sum(val<1.e-7)),errors=qq.tolist(),base=float(val[0])))
    Path('runs/'+tag+'.json').write_text(json.dumps(result,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
