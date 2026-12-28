"""Adjoint of exact spheres and arbitrary dispersive pairs (real or holomorphic).
Entrance-stop geometry only. No clipping, conjugation, or physical test in the
analytic continuation. Final candidates must be retraced as real glass.
"""
from r3_glass import G,V,unique,names,load,report,np,Path,json,pupil
from base import grid,measure
from duty import pace


def material(u,xp):
    # (n_d, log V, partial dispersion) per element.
    z=u.reshape(-1,2,3)
    n=z[:,:,0];a=(n-1.)*xp.exp(-z[:,:,1]);s=z[:,:,2]
    return xp.stack((n+(1.-s)*a,n,n-a*s),axis=2)


def coordinates(g):
    d=g[...,0]-g[...,2]
    n=g[...,1]
    return np.stack((n,np.log((n-1.)/d),(n-g[...,2])/d),axis=-1).reshape(g.shape[:-2]+(6,))


def move(x,g,anchor,xp):
    # For fixed x this is an exact d-line Gaussian transport.
    n=g[:,0,1];m=g[:,1,1]
    u=(anchor[0]-1.)/(n-1.)
    v=(anchor[1]-1.)/(m-1.)
    scale=xp.stack([u,u,v,n/anchor[0],1.+0.*n,m/anchor[1],1.+0.*n],axis=1)
    return x*scale,scale


def gaussian(z,g,f,xp):
    n=g[:,0,1];m=g[:,1,1]
    ni=[1.,n,1.,m,1.]
    c=[q*.01 for q in z[:,:3].T]
    t=[q*10. for q in z[:,3:6].T]
    A=1.;p=0.
    saved=[]
    for j in range(3):
        jump=ni[j+1]-ni[j]
        p=p-c[j]*jump*A
        saved.append((jump,ni[j+1],p,A))
        A=A+t[j]*p/ni[j+1]
    c.append((p+1./f)/((1.-m)*A))
    t.append(f*A+.1*z[:,6])
    def pull(dc,dt,material_grad=None):
        # Adjoint of the d-line shape constraint, including the physical sensor.
        dp=dc[3]/((1.-m)*A)
        da=dt[3]*f-dc[3]*c[3]/A
        if material_grad is not None:
            material_grad[:,1,1]+=dc[3]*c[3]/(1.-m)
        for j in range(2,-1,-1):
            dn,u,v,y=saved[j]
            dt[j]=dt[j]+v*da/u
            dp=dp+t[j]*da/u
            if material_grad is not None:
                if j!=1:
                    material_grad[:,j//2,1]-=v*da*t[j]/(u*u)+c[j]*y*dp
                else:material_grad[:,0,1]+=c[j]*y*dp
            dc[j]=dc[j]-dn*y*dp
            da=da-dn*c[j]*dp
        return xp.stack([.01*dc[j]for j in range(3)]+[10.*dt[j]for j in range(3)]+[.1*dt[3]],axis=1)
    return c,t,pull


class Adjoint:
    def __init__(self,xp,k=-1):
        self.xp=xp
        if k==-1:nodes=pupil()[0]
        else:
            nodes=grid(k)[0]
            nodes=nodes[nodes[:,2]>0.]
        self.nodes=nodes
        self.nr=len(nodes)
        self.q=[xp.asarray(v[None,None,None,:]*6.25)for v in nodes[:,:2].T]
        a=np.sin(np.deg2rad([0.,1.5,3.]))
        self.p=[xp.asarray(v[None,:,None,None])for v in (0.*a,a)]
        self.w=xp.asarray(nodes[:,2]/nodes[:,2].sum()/3.)[None,None,None,:]
        self.rays=0
    def evaluate(self,z,g,f,grad=True):
        xp=self.xp
        c,t,pull=gaussian(z,g,f,xp)
        n=[1.,g[:,0,None,:,None],1.,g[:,1,None,:,None],1.]
        x,y=self.q
        l,m=self.p
        states=[]
        self.rays+=9*self.nr*len(z)
        for j in range(4):
            a=c[j][:,None,None,None];d=t[j][:,None,None,None]
            u=n[j]**2;v=n[j+1]**2
            r=x*x+y*y
            w=xp.sqrt(u-l*l-m*m)
            b=w-a*(x*l+y*m)
            gamma=xp.sqrt(b*b-a*a*u*r)
            out=xp.sqrt(gamma*gamma+v-u)
            tau=a*r/(b+gamma)
            xx=x+tau*l;yy=y+tau*m
            K=(v-u)/(out+gamma)
            phi=a*K
            ll=l-phi*xx;mm=m-phi*yy
            W=xp.sqrt(v-ll*ll-mm*mm)
            h=(d-tau*w)/W
            if grad:states.append((x,y,l,m,w,a,u,r,b,gamma,out,tau,xx,yy,K,phi,ll,mm,W,h))
            x=xx+h*ll;y=yy+h*mm
            l,m=ll,mm
        # The half-pupil reduction exploits exact reflection of all x-components.
        # A common offset stabilizes the spectral derivatives on the marginal field.
        y=y-y[:,:,1:2,:1]
        y=y-(self.w*y).sum(axis=(2,3),keepdims=True)
        Q=1.e6/3.
        if grad=='residual':
            w=xp.sqrt(Q*self.w)
            return xp.stack((w*x,w*y),axis=-1).reshape(len(z),-1)
        score=Q*(self.w*(x*x+y*y)).sum(axis=(1,2,3))
        if not grad:return score
        dx=2.*Q*self.w*x;dy=2.*Q*self.w*y
        dl=0.;dm=0.
        dc=[None]*4;dt=[None]*4
        materials=xp.zeros_like(g,dtype=xp.result_type(g,z)) if grad=='all' else None
        def reduce(x):return x.sum(axis=(1,2,3))
        for j in range(3,-1,-1):
            x,y,l,m,w,a,u,r,b,gamma,out,tau,xx,yy,K,phi,ll,mm,W,h=states.pop()
            dd=(dx*ll+dy*mm)/W
            dt[j]=reduce(dd)
            dl=dl+h*(dx+ll/W*dd)
            dm=dm+h*(dy+mm/W*dd)
            dphi=-dl*xx-dm*yy
            dc0=dphi*K
            dg=-dphi*phi/out
            dx=dx-phi*dl;dy=dy-phi*dm
            ds=dx*l+dy*m-w*dd
            db=-ds*tau/(b+gamma)
            dg=(dg+db)/gamma
            dc0=dc0+ds*r/(b+gamma)-dg*a*u*r
            db=db+dg*b
            dr=ds*a/(b+gamma)-.5*dg*a*a*u
            dc[j]=reduce(dc0-db*(l*x+m*y))
            dw=db-dd*tau
            if materials is not None:
                # u and v are squared refractive indices. Each glass contributes
                # once as an incident medium and once as an outgoing medium.
                if j%2==0:
                    dn=n[j+1]*(-dd*h/W+dphi*a/out)
                else:
                    dn=n[j]*(dw/w-dphi*a/out-dg*a*a*r)
                materials[:,j//2,:]+=dn.sum(axis=(1,3))
            dl=dl+tau*dx-a*db*x-l/w*dw
            dm=dm+tau*dy-a*db*y-m/w*dw
            dx=dx+2.*dr*x-a*db*l
            dy=dy+2.*dr*y-a*db*m
        shape=pull(dc,dt,materials)
        if materials is not None:return score,shape,materials
        return score,shape


def test(xp,k):
    # Compare against fourteen repeated design perturbations, and against
    # the full canonical variation computed by r3_action if available.
    keys=('r3focus','r2flint00','r3split1','r2fit180','r2finite')
    a=Adjoint(xp,k)
    z,i,s=map(np.stack,zip(*map(load,keys)))
    assert np.all(s==10)
    f=xp.asarray(z[:,8]+100.)
    x=xp.asarray(z[:,:7]);g=xp.asarray(G[i])
    def cpu(u):return xp.asnumpy(u)if xp is not np else u
    val,grad=a.evaluate(x,g,f)
    if xp is not np:pace(xp)
    dg=xp.stack([a.evaluate(x+1.e-23j*v,g,f,False).imag*1.e23 for v in xp.eye(7)],axis=1)
    rel=np.max(abs(cpu(dg-grad))/(1.+abs(cpu(grad))))
    error=np.max(abs(cpu(dg-grad)))
    if k==-1:
        ref=np.array([report(t)['score']*400. for t in keys])
        assert np.max(abs(cpu(val)-ref))<1.e-8
    else:ref=np.array([measure(u,j,10,k,0.)[0]**2 for u,j in zip(z,i)])
    print('adjoint',k,'value',np.max(abs(cpu(val)-ref)),'derivative',error,rel)
    assert np.max(abs(cpu(val)-ref))<1.e-8 and rel<5.e-8
    # Complex off-axis continuation. Differentiate holomorphic gradient
    # by a real symmetric stencil to avoid subtracting imaginary bases.
    w=x[1:2].astype(xp.complex128)
    e=xp.asarray(np.array([.02,-.16,.14,.8,-.03,.14,.05]))[None,:]
    w=w+.012j*e
    def q(x):return a.evaluate(x,g[1:2],f[1:2],False)
    v,J=a.evaluate(w,g[1:2],f[1:2])
    h=1.e-4
    truth=((q(w-2*h*e)-q(w+2*h*e))+8.*(q(w+h*e)-q(w-h*e)))/(12*h)
    herror=float(abs((J*e).sum()-truth[0])/(1.+abs(truth[0])))
    assert herror<1.e-6
    return dict(k=k,n=len(keys),score_error=float(np.max(abs(cpu(val)-ref)))/400.,
        derivative_error=float(error),derivative_scaled=float(rel),complex_test=herror)


if __name__=='__main__':
    import sys
    device=sys.argv[1]
    if device=='gpu':import cupy as xp
    else:xp=np
    rows=[test(xp,k)for k in (-1,3,8)]
    Path('runs/r3adjoint_'+device+'.json').write_text(json.dumps(rows,indent=2)+'\n')
