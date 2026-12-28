"""Exact variable projection plus a short-memory optical secant metric on GPU."""
import r3_projective as pro
import r3_fastpupil as fp
from r3_physical import *


def source():
    t=Path('r3_shell.cu').read_text()
    return '\n'.join((pro.source(),t[:t.index('extern "C"')],t[t.index('namespace shell {\n// Trial')
              :t.index('// State per pair:')],Path('r3_projective.cu').read_text()))


@lru_cache(None)
def module():
    mod=cp.RawModule(code=source(),options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    return tuple(mod.get_function(k)for k in ('mixed','remap','curved_step'))+(cp.asarray(angles()),)


@lru_cache(None)
def data(n):
    a=fp.table(n);z=np.tile(a,(3,1));f=z[:,3].astype(np.int32)
    w=z[:,2]/3.
    s=(np.arange(3)[:,None]==f[None,:])*w
    assert np.max(abs(s.sum(axis=1)-1.))<1.e-12
    return tuple(map(cp.asarray,(a,s,f,np.sqrt(w/3.)*1.e3)))


def raw(z,g,n,inspect=False):
    compute,remap,_,angles0=module()
    nodes,s,field,weight=data(n)
    B=len(z);N=len(nodes);M=3*N
    assert z.shape==(B,9) and g.shape==(B,2,3)
    assert z.flags.c_contiguous and g.flags.c_contiguous and z.dtype==g.dtype==cp.float64
    pace(cp)
    h=cp.empty((B,M,2,14));checks=cp.empty((B,M,4))
    compute(((B*M+127)//128,),(128,),(z,g,nodes,angles0,np.int32(B),np.int32(N),h,checks))
    info=cp.max(checks,axis=1)
    # A field has one mean over three colours, x vanishes by reflection.
    means=s @ h[:,:,1,:]
    h[:,:,1,:]-=means[:,field,:]
    h*=weight[None,:,None,None]
    h=h.reshape(B,M*2,14)
    gram=h.transpose(0,2,1)@h
    mat=cp.empty((B,40))
    remap(((B+63)//64,),(64,),(cp.ascontiguousarray(gram),info,z,np.int32(B),mat))
    return (mat,h,gram) if inspect else mat


def flow(z,g,num,n,penalty,lam,cap,arm,diagnose=False):
    _,_,step,_=module()
    b=len(z)
    state=cp.zeros((b,96))
    assert 0<=arm<=3
    width=3 if arm&2 else 0
    track=[]
    for j in range(num+1):
        if arm&1:m=raw(z,g,n)
        else:m=fp.flow(z,g,0,n,0.,0.,0.,True)
        step(((b+63)//64,),(64,),(z,g,m,state,np.int32(b),np.int32(j==0),np.int32(j==num),
            np.float64(penalty),np.float64(lam),np.float64(cap),np.int32(width)))
        if diagnose:track.append(state[:,9].copy())
    return (state,cp.stack(track)) if diagnose else state


def projected(mat):
    G=np.zeros((len(mat),8,8))
    i,j=np.tril_indices(8);G[:,i,j]=G[:,j,i]=mat[:,:36]
    h=G[:,7:8,7:8];p=G[:,:7,7:8]
    return G[:,:7,:7]-p*p.transpose(0,2,1)/h


def test(label='r3projGpu'):
    proof=read('runs/r3projective.json')
    assert proof['source']==sha256(pro.source().encode()).hexdigest()
    X=[];P=[]
    for r in proof['rows']:
        z,i,s=load(r['key']);assert s==10
        z[6]+=r['shift'];X.append(z);P.append(i)
    X=np.array(X);P=np.array(P)
    x=cp.asarray(X);g=cp.asarray(G[P])
    records=[]
    for n in (-7,(6,6),0):
        M,h,gram=raw(x,g,n,True)
        H=gram.get();T=M.get()
        assert np.all(T[:,39]==1.)
        expected=[];a=fp.table(n)
        parts=[a[a[:,3]==j,:3].copy()for j in range(3)]
        errors=[]
        for k,(z,p)in enumerate(zip(X,P)):
            J=pro.model(z,G[p],parts)
            D,R,B,dd=pro.derivative(J)
            assert T[k,38]+.1*(z[6]+D)>60.
            u=np.column_stack((R,B))
            expected.append(u.T@u)
            m=J.T@J
            j=np.sqrt(np.diag(m))
            errors.append(float(np.max(abs(m-H[k])/np.outer(j,j))))
        w=np.stack(expected)
        sig=np.sqrt(np.diagonal(w,axis1=1,axis2=2))
        err=float(np.max(abs(w-projected(T))/sig[:,None,:]/sig[:,:,None]))
        v=dict(rule=n,raw=max(errors),projected=err,cases=len(x))
        assert max(v['raw'],err)<1.e-7,v
        print(v)
        records.append(v)
    del h
    y=x.copy();t=fp.flow(y,g,7,0,1500.,1.e-8,.08)
    checks=[]
    for mode in range(4):
        a=x.copy();s,u=flow(a,g,7,0,1500.,1.e-8,.08,mode,True)
        delta=float(cp.max(abs(y-a)))
        m=u.get()
        assert np.all(np.diff(m,axis=0)<=0.)and np.isfinite(m).all()
        if mode==0:
            assert delta==0. and np.array_equal(s[:,:53].get(),t.get())
        v=dict(mode=mode,geometry_change=delta,corrections=int(cp.sum(s[:,94])),best=float(np.min(m[-1])/400.))
        print(v)
        checks.append(v)
    o=dict(kernel=sha256(source().encode()).hexdigest(),fast=sha256(fp.source().encode()).hexdigest(),
         tests=records,updates=checks,gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    Path('runs/'+label+'.json').write_text(json.dumps(o,indent=2)+'\n')


if __name__=='__main__':test(*sys.argv[1:])

