"""Batch full-colour OTF and constrained nonlinear fitting in CUDA FP64."""
from model import *
from duty import pace
from sqp import dual
import cupy as cp
from numpy.polynomial.legendre import leggauss

source=Path('wide.cu').read_text().split('extern "C" __global__ void chain')[0]+Path('sector.cu').read_text()
stop_slot=int(os.getenv('SECTOR_SLOT','4'))
assert stop_slot in (3,4)
kernel=cp.RawModule(code=source,options=('--std=c++17',f'-DSTOP_GAP_INDEX={2*stop_slot-1}'))
power=json.loads(Path('runs/bulk_power.json').read_bytes())['known']
alpha=np.array([power.get(name,[np.nan]*3) for name in names])
labels=['ctt','ct2','cf9','cft','grey204','grey102','ct9','xf2']


@lru_cache(None)
def quad(n,m):
    x,y=leggauss(n);z,w=leggauss(m)
    t,u=np.meshgrid((x+1.)*.5,z,indexing='ij')
    a=np.column_stack([t.ravel(),u.ravel(),np.outer(y*.5,w*.5).ravel()])
    q=np.column_stack([np.vstack([a,a]),np.repeat([1.,-1.],n*m)])
    assert len(q)*3<=256 and abs(q[:,2].sum()-2.) < 1.e-13
    return cp.asarray(q)


def evaluate(z,glasses,ext,limits,E,F,n,m,k=1):
    total=len(z)
    b=total//k
    assert total==b*k and z.shape==(total,33) and z.dtype==cp.float64
    assert z.flags.c_contiguous and glasses.flags.c_contiguous and ext.flags.c_contiguous
    assert ext.shape==(b,8,3) and glasses.shape==(total,8,3)
    S=cp.empty((total,61));errors=cp.zeros(total,cp.int32)
    M=cp.empty((total,12,10));C=cp.empty((total,52))
    Y=cp.empty((total,8,6*n*m+1))
    disk=cp.asarray(grid(1)[1:-3,:].copy())
    launch=kernel.get_function
    launch('prepare')(((total+127)//128,),(128,),(z,glasses,np.int32(stop_slot),np.int32(total),np.int32(33),np.int32(1),S,S,errors,np.float64(E),np.float64(F)))
    launch('analyze_sector')((total,),(256,),(S,ext,disk,limits,np.float64(E),np.int32(k),M,C,errors))
    block=1<<(6*n*m-1).bit_length()
    launch('optical_sector')((total*8,),(block,),(S,ext,M,quad(n,m),np.int32(2*n*m),np.int32(k),Y,errors))
    if os.getenv('SECTOR_DIAG')=='1':
        print('M',M[0].get(),'disk',disk.sum(0).get(),'quad',quad(n,m).sum(0).get())
        print('S',S[0].get(),'Y',Y[0,:,0].get(),'energy',cp.linalg.norm(Y[0],axis=1).get())
    return Y.reshape(b,k,-1),C.reshape(b,k,-1),errors.reshape(b,k)


def trace(z,ids,preset,n,m,jac=False,h=4.e-7):
    gap,margin,stop,dist,E,F,cap=preset[:7]
    tip=preset[7] if len(preset)>7 else stop
    limits=cp.asarray([gap,margin,stop,dist,cap,tip])
    g=cp.asarray(G[ids]);ext=cp.asarray(alpha[ids])
    assert np.isfinite(alpha[ids]).all()
    k=34 if jac else 1
    if jac:
        stencil=cp.vstack((cp.zeros(33),cp.eye(33)*h))
        q=(z[:,None,:]+stencil[None,:,:]).reshape(-1,33)
    else:q=z
    g=cp.repeat(g,k,axis=0)
    y,c,errors=evaluate(cp.ascontiguousarray(q),g,ext,limits,E,F,n,m,k)
    valid=(errors==0).all(axis=1)&cp.isfinite(y).all(axis=(1,2))&cp.isfinite(c).all(axis=(1,2))
    y=cp.where(valid[:,None,None],y,0.)
    c=cp.where(valid[:,None,None],c,0.)
    if jac:
        y[:,1:]=(y[:,1:]-y[:,:1])/h
        c[:,1:]=(c[:,1:]-c[:,:1])/h
    return y,c,valid


def spec(k):
    d=json.load(open('runs/'+k+'_envelope.json'))
    assert d.get('slot',4)==stop_slot
    return d['reserve']+[d.get('cap_limit',.995)]+([d['apex']] if 'apex' in d else [])


def test():
    import optimize
    optimize.absorption=lambda k:np.array(power[k])
    os.environ['WIDE_DISCRETE']='0'
    out=[]
    for key in (labels if stop_slot==4 else ['branch_match43']):
        preset=spec(key)
        a,b,stop,dist,E,F,cap=preset[:7]
        z,I=load(key)
        job=optimize.Task(I,stop_slot,gap=a,margin=b)
        job.stop_clearance=stop;job.full_stop=False;job.dlimit=dist;job.cap_limit=cap
        job.extras=tuple(sorted(set(np.arange(1,53)*30./52.)-set(job.fields)))
        for n,m in ((3,4),(4,5),(5,7)):
            pace(cp)
            y,c,v=trace(cp.asarray(z[None,:]),I[None,:],preset,n,m,True)
            assert bool(v[0]),key
            Y=y[0].get();C=c[0].get()
            r,g,mt=job.evaluate(np.r_[z,E,F],n,m)
            rr=Y[0].reshape(8,-1);area=rr[:,0]
            val=Y[0]@Y[0]/8.
            grad=Y[1:]@Y[0]/4.
            ref=r.j[:,:33].T@r.v/4.
            err=float(np.max(abs((1-np.linalg.norm(rr,axis=1))-mt.v.ravel())))
            dn=float(np.linalg.norm(grad-ref)/np.linalg.norm(ref))
            da=float(np.max(abs(area-r.v[:8])))
            print(key,n,m,round(val,11),'max MTF error',err,'area',da,'grad relative',dn,'violation',C[0].max(),flush=True)
            assert abs(val-np.mean((1-mt.v)**2))<1.e-10 and err<1.e-9 and da<1.e-10
            assert dn<.012
            assert C[0].max()<.00025
            out.append(dict(key=key,n=n,m=m,score=val,mtf_error=err,area_error=da,gradient_error=dn,violation=C[0].max()))
    Path('runs/'+os.getenv('SECTOR_TEST','sector_test' if stop_slot==4 else 'sector_test_35')+'.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


def objective(y,c,valid,mu):
    return cp.where(valid,cp.sum(y*y,axis=1)+mu*mu*cp.sum(cp.maximum(0.,c)**2,axis=1),cp.inf)


def refine(Z,I,preset,sequence,verbose=False):
    """Equality of step budgets per design, with rejection by actual merit."""
    z=cp.asarray(np.ascontiguousarray(Z,dtype=float))
    assert z.shape[1]==33
    b=len(z);t0=time.monotonic()
    diag=cp.diag(cp.asarray([1.]*16+[.09]*15+[1.,6.25]))
    eye=cp.eye(52)[None,:,:]
    for n,m,steps,mu in sequence:
        lam=cp.full(b,1.e-5)
        for iteration in range(steps):
            pace(cp)
            y,c,ok=trace(z,I,preset,n,m,True,h=5.e-7)
            J=y[:,1:];T=c[:,1:]
            A=J@J.transpose(0,2,1)+lam[:,None,None]*diag
            w=cp.linalg.solve(A,cp.concatenate([-J@y[:,0,:,None],T],axis=2))
            dualmat=T.transpose(0,2,1)@w
            H=dualmat[:,:,1:]+eye/(mu*mu)
            d=cp.sqrt(cp.diagonal(H,axis1=1,axis2=2))
            rhs=cp.ascontiguousarray((c[:,0]+dualmat[:,:,0])/d)
            h=cp.ascontiguousarray(H/d[:,None,:]/d[:,:,None])
            eta=cp.empty_like(rhs)
            dual((b,),(64,),(h,rhs,eta,np.float64(0.),np.int32(b),np.int32(19)))
            step=w[:,:,0]-(w[:,:,1:]@(eta/d)[:,:,None])[:,:,0]
            trial=z+step
            y1,c1,ok1=trace(trial,I,preset,n,m)
            base=objective(y[:,0],c[:,0],ok,mu)
            new=objective(y1[:,0],c1[:,0],ok1,mu)
            take=(new<base)&ok&ok1
            z=cp.where(take[:,None],trial,z)
            lam=cp.clip(lam*cp.where(take,.55,4.),2.e-10,.1)
        if verbose:
            y,c,v=trace(z,I,preset,n,m)
            F=cp.sum(y[:,0]**2,axis=1)/8
            merit=objective(y[:,0],c[:,0],v,mu)/8
            print('fit',n,m,steps,mu,'median/min',np.quantile(merit.get(),[.5,0]),'control',F[-1].item(),
                  'violation',c[-1,0].max().item(),'seconds',round(time.monotonic()-t0,2),flush=True)
    return z.get()


if __name__=='__main__':test()
