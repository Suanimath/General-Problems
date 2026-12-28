"""Rebuild the ray Gram matrices with different pupil nodes per wavelength.

Arm 8 exchanges only the last cheap rule (90 for 90).
Arm 9 also exchanges the middle rule, reinvesting exactly the saved rays.
"""
from types import FunctionType,SimpleNamespace
from r3_physical import *
import r3_focusbank as bank
import r3_fastpupil as fp
import r3_spectraloptics as sp


def source():
    text=fp.source()
    assert text.count('nodes+4*(j%n);')==1
    return text.replace('nodes+4*(j%n);','nodes+4*j;')


@lru_cache(None)
def obtain():
    obj=cp.RawModule(code=source(),options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    return obj.get_function('normal_rays'),obj.get_function('take_step'),cp.asarray(angles())


@lru_cache(None)
def points(key):
    # fp.flow uses len(table) for the number of points per colour.
    # The kernel reads the underlying colour-major buffer as a flat double*.
    u=sp.table(key)
    return cp.asarray(u.reshape(u.shape[1],12))


def bind(fn,**items):
    return FunctionType(fn.__code__,dict(fn.__globals__,**items),fn.__name__,fn.__defaults__)


spectral=bind(fp.flow,obtain=obtain,points=points)


def flow(z,g,num,n,*args):
    return (spectral if isinstance(n,str) else fp.flow)(z,g,num,n,*args)


def budget(k):
    assert k in (8,9)
    n,m,rules=(8192,5456,(2,3,'C9')) if k==8 else (8240,5568,(2,'C7','C9'))
    sizes=[3*sp.table(q).shape[1] if isinstance(q,str) else 3*len(fp.table(q)) for q in rules]
    stages=[(j,a,*t)for a,(j,_,*t)in zip(rules,SCHEDULE)]
    dense=9*515*2
    final=sum((j+1)*3*len(fp.table(t))for t,j,*_ in bank.FINAL)
    slots=[n*sizes[0],m*sum(i*(j+1)for i,(j,*_)in zip(sizes,stages)),bank.DENSE*dense,bank.FINALISTS*(final+dense)]
    assert sum(slots)==25919136
    return dict(n=n,main=m,dense=bank.DENSE,polished=bank.FINALISTS,slots=slots,total=sum(slots),stages=stages,end=bank.FINAL)


fit=bind(bank.fit,budget=budget,fp=SimpleNamespace(flow=flow))


def identify():
    return dict(kernel=sha256(source().encode()).hexdigest(),unchanged=sha256(fp.source().encode()).hexdigest(),
        proposal=sha256(bank.proposal.source().encode()).hexdigest(),
        nodes={u:sha256(sp.table(u).tobytes()).hexdigest()for u in ('C5','C7','C9')},
        fit=sha256(Path('r3_focusbank.py').read_bytes()).hexdigest(),
        code=sha256(Path(__file__).read_bytes()).hexdigest())


def check(tag='r3colourCheck'):
    data=identify();doc=read('runs/r3bankCheck.json')
    assert data['unchanged']==doc['kernel']and data['proposal']==doc['proposal']
    keys=sp.lists()[0];dataset=[load(key)for key in keys]
    x=cp.asarray(np.stack([z for z,i,s in dataset]))
    g=cp.asarray(np.stack([G[i]for z,i,s in dataset]))
    tests={}
    for key in data['nodes']:
        t=sp.table(key)
        h=np.stack([sp.normal(z,G[i],t)for z,i,s in dataset])
        v=spectral(x,g,0,key,1.,1.,1.,True).get()
        assert np.all(v[:,39]==1)
        a,b=np.tril_indices(8);d=np.sqrt(np.diagonal(h,axis1=1,axis2=2))
        err=np.max(abs(v[:,:36]-h[:,a,b])/(d[:,a]*d[:,b]))
        assert err<1.e-9
        tests[key]=dict(count=len(h),error=float(err),slots=3*t.shape[1])
        print(key,tests[key])
    for q in (2,3,(6,6),(9,9),0):
        assert cp.all(flow(x,g,0,q,.3,.4,.5,True)==fp.flow(x,g,0,q,.3,.4,.5,True))
    out=dict(identity=data,tests=tests,budgets=[budget(8),budget(9)])
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=2)+'\n')


def run(tag='r3colour',codes='all',methods='89'):
    ref=read('runs/r3colourCheck.json')
    assert identify()==ref['identity']
    keys=[row['tag'].split('_')[-1]for row in read('runs/r3pv_audit.json')] if codes=='all' else codes.split(',')
    for ix,code in enumerate(keys):
        key='r3bank5_'+code
        original=read('runs/'+key+'.json')
        base=Path('runs/'+key+'.npz')
        assert sha256(base.read_bytes()).hexdigest()==original['file']
        for u in np.roll(list(map(int,methods)),ix%len(methods)):
            k=int(u);name=tag+str(k)+'_'+code
            target=Path('runs/'+name+'.npz');log=target.with_suffix('.json')
            if log.exists():
                r=read(log)
                assert (sha256(target.read_bytes()).hexdigest()==r['file']and r['identity']==ref['identity']and
                    r['input']==original['file']and r['rule']==k)
                print(name,'reuse');continue
            p,a,d=bank.nested(code,original['seed'],budget(k)['n'])
            assert all(d[f]==original[f]for f in ('order','law','mode','power','trials','candidates','seed','pairs','steps','histogram'))
            with np.load(base)as v:assert all(np.array_equal(a[f][:8192],v[f])for f in a)
            d.update(fit(p,a,k))
            with np.load(base)as v:
                assert np.array_equal(a['cost'][:8192],v['cost'])
                if k==8:
                    assert np.array_equal(a['stage'],v['stage'])
                    assert np.array_equal(a['tracking'][:2],v['tracking'][:2])
            np.savez_compressed(target,**a)
            d.update(tag=name,source=key,input=original['file'],identity=ref['identity'],rule=k,
                file=sha256(target.read_bytes()).hexdigest(),device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
            assert d['device']==original['device']
            log.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
            print(name,d['best'],d['best_glass'],d['eligible'],round(sum(d['time']),2))


if __name__=='__main__':
    if len(sys.argv)==1:check()
    else:run(*sys.argv[1:])

