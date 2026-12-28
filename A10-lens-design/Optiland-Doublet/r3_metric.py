"""Full chromatic Hessian from one adjoint sweep on 14 complex designs.
Coordinates match the published in-repository Schur selector. The curvature
of the optical residual is included even when the origin is not stationary.
"""
from r3_adjoint import *
from r3_profbase import SG,SM,spectral,schur
import sys,time


def reduced(fun,x,u,n0,f,grad=True):
    xp=fun.xp
    g=material(u,xp)
    z,d=move(x,g,n0,xp)
    if not grad:return fun.evaluate(z,g,f,False)
    r,H,K=fun.evaluate(z,g,f,'all')
    for k,ch,t in ((0,[0,1],3),(1,[2],5)):
        n=g[:,k,1]
        K[:,k,1]+=z[:,t]*H[:,t]/n-(z[:,ch]*H[:,ch]).sum(axis=1)/(n-1.)
    n=g[:,:,1]
    contrast=g-n[:,:,None]
    mixed=(K*contrast).sum(axis=2)
    spectrum=xp.stack((K.sum(axis=2)+mixed/(n-1.),-mixed,-(K[:,:,0]+K[:,:,2])*(g[:,:,0]-g[:,:,2])),axis=2)
    return r,xp.concatenate((H*d,spectrum.reshape(-1,6)),axis=1)


def metric(key,xp,k=3,f=None,verify=False):
    a=Adjoint(xp,k)
    z,i,s=load(key);assert s==10
    if f is None:f=z[8]+100.
    units=xp.asarray(np.r_[SG,SM])
    N0=G[i,1]
    d=xp.zeros((14,13),dtype=xp.complex128)
    d[1:]=1.e-20j*xp.eye(13)*units
    y=xp.asarray(np.r_[z[:7],coordinates(G[i])])+d
    r,g=reduced(a,y[:,:7],y[:,7:],N0,f)
    def cpu(x):return x.get()if xp is not np else x
    if xp is not np:pace(xp)
    r=cpu(.5*r)
    grad=cpu(.5*units*g)
    H=grad[1:].imag.T*1.e20
    g=grad[0].real
    test=abs(r[1:].imag*1.e20-g)/(1.+abs(g))
    err=np.linalg.norm(H-H.T)/np.linalg.norm(H)
    assert np.max(test)<2.e-8 and err<1.e-10,(np.max(test),err)
    H=.5*(H+H.T)
    info=dict(key=key,energy=2.*r[0].real,symmetry=err,max_scaled_error=np.max(test),labels=a.rays)
    if verify:
        h=xp.asarray(np.r_[z[:7],G[i].ravel()])
        Z=h+1.e-20j*xp.eye(13)
        rr,dx,db=a.evaluate(Z[:,:7],Z[:,7:].reshape(-1,2,3),f,'all')
        guess=xp.concatenate((dx,db.reshape(-1,6)),axis=1)
        rel=abs(cpu(rr.imag)*1.e20-cpu(guess.real[0]))/(1.+abs(cpu(guess.real[0])))
        info['error_unscaled']=np.max(rel)
        assert np.max(rel)<1.e-7
        cpu_path=Path('runs/'+key+'_schur.npz')
        if cpu_path.exists()and k==3:
            base=np.load(cpu_path)
            G0=base['g'];H0=base['H']+base['R']
            rel=lambda u,v:np.linalg.norm(u-v)/np.linalg.norm(u)
            b,j,U,_=schur(H0,G0);d,l,T,_=schur(H,g)
            info['relative_to_old_finite_stencil']=[float(x)for x in (rel(H,H0),rel(g,G0),rel(b,d),rel(U,T))]
    return info,g,H


def test(xp):
    data=[]
    for name in ('r2flint00','r3split1','r3focus','r2flint01','r2finite','r3split0'):
        q,g,H=metric(name,xp,verify=True)
        print(q)
        data.append(q)
    return data


if __name__=='__main__':
    dev=sys.argv[1]
    if dev=='gpu':import cupy as xp
    else:xp=np
    records=test(xp)
    Path('runs/r3metric_'+dev+'.json').write_text(json.dumps(records,indent=2)+'\n')
