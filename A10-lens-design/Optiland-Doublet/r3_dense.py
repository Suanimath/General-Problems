"""Ray-parallel dense readout, including the native feasibility checks.
The original host-locked evaluation remains a separate call on every winner.
"""
from r3_parallel import *
from functools import lru_cache


@lru_cache(None)
def kernels():
    m=Path('model.cpp').read_text()
    raw=Path('r3_dense.cu').read_text()
    p=m[m.index('  double frac='):m.index('  if(info) {')]
    c=m[m.index('  double r1='):m.index('  return M+17;')]
    src=m+'\n'+raw.replace('/*GAUSSIAN*/',p.replace('return 0;','return;')).replace('/*CHECKS*/',c)
    q=cp.RawModule(code=src,options=('--std=c++17',))
    return q.get_function('rays5'),q.get_function('reduce5')


@lru_cache(None)
def fixed(k):
    p=cp.asarray(grid(k)[0]);s=np.arange(3)*.0261799387799149437
    a=cp.asarray(np.column_stack((np.sin(s),np.cos(s))))
    return p,a


def evaluate(x,i,k=5,eps=0.):
    first,last=kernels()
    z=cp.ascontiguousarray(cp.asarray(x))
    g=cp.asarray(G[i])
    p,a=fixed(k)
    B=len(z);chunks=(len(p)+127)//128
    tmp=cp.empty((B,9,chunks,10))
    out=cp.ones((B,20),dtype=cp.float64)
    assert z.dtype==g.dtype==cp.float64 and z.shape==(B,9) and g.shape==(B,2,3) and g.flags.c_contiguous
    first((B*9*chunks,),(128,),(z,g,p,a,np.int32(len(p)),np.int32(chunks),tmp))
    last(((B+63)//64,),(64,),(z,g,tmp,np.int32(B),np.int32(chunks),out,np.float64(eps)))
    return out.get()


def parallel_check(x,I,S):
    assert np.all(S==10)
    x=x.copy();x[:,8]=FIXED_F-100.
    pace(cp)
    result=evaluate(x,I)
    return x,1.e3*np.sqrt(result[:,17]/3.),result[:,:17].max(axis=1)


def test(keys):
    records=[]
    for name in keys:
        p=np.load('models/'+name+'.npz')
        z=p['z'].reshape(-1,9);i=np.tile(p['i'],(len(p['probes']),1))
        v=p['v'].ravel();r=p['rms'].ravel()
        assert np.all(p['s']==10)
        y=[]
        for j in range(0,len(z),96):
            pace(cp)
            y.append(evaluate(z[j:j+96],i[j:j+96]))
        y=np.concatenate(y)
        good=y[:,:17].max(axis=1)<=0.
        rms=1.e3*np.sqrt(y[:,17]/3.)
        assert np.array_equal(good,v<=0.)
        ok=r<100.
        er=float(np.max(abs(rms[ok]-r[ok])))
        ev=float(np.max(abs(y[ok,:17].max(axis=1)-v[ok])))
        print(name,len(z),'eligible',sum(good),'max',er,ev)
        assert er<1.e-8 and ev<1.e-10
        rec=dict(source=name,labels=len(z),eligible=int(sum(good)),checked_for_value=int(sum(ok)),
                 max_delta_um=er,max_delta_constraint=ev)
        # The weighted common-focus derivative must predict a uniform physical
        # detector translation. Cross-check all three accumulated coefficients.
        X=z[::11].copy();X[:,6]+=3.1
        pace(cp)
        h=evaluate(X,i[::11])
        a,b,c=y[::11,17:].T
        err=max(abs(h[:,17]-(a+.62*b+.31**2*c)))
        assert err<1.e-10
        rec['defocus_test']=err
        records.append(rec)
    Path('runs/r3dense.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__':test(['r3compact','r3xfer6'])
