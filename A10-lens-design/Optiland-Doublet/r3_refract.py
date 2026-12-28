"""Use the first failed ray grid as a trigger for a physical correction.

The number of attempted rays, starting roots and update slots does not grow.
The first attempt is charged exactly as in the control. Further attempts
are spent on a different initial geometry only when no update was possible.
"""
from pathlib import Path
import sys,json
from types import SimpleNamespace
from functools import lru_cache
import numpy as np
import r3_balance as ab

def source():
    return dict(ab.sources(),**{name:ab.h(name)for name in ('r3_refract.py','r3_refract.cu')})

def freeze(name='r3refract'):
    before=ab.plan('r3balance')
    rows=sorted(before['rows'],key=lambda r:r['key']!='2011')
    doc=dict(input=ab.h(ab.path('r3balance_plan')),sources=source(),rows=rows,arm=5,
        design_case='2011',rays=6479784,roots=98568,
        interpretation='Post hoc on all 24, starting with the one failure. Same seeds. No time comparison.')
    path=name+'_plan'
    if ab.path(path).exists():assert ab.get(path)==doc
    else:ab.put(path,doc)
    print(path,ab.h(ab.path(path)))

def plan(name):
    d=ab.get(name+'_plan')
    assert d['sources']==source()and d['input']==ab.h(ab.path('r3balance_plan'))
    return d

@lru_cache(None)
def gpu():
    import cupy as cp
    src=Path('r3_refract.cu').read_text()
    return cp.RawKernel(src,'aperture',options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))

def setup():
    import r3_neighbor_gpu as g
    from duty import pace
    cp=g.cp
    capture={}
    def evaluate(z,glass,num,n,penalty,lam,step):
        if n!=3:return g.quota.evaluate(z,glass,num,n,penalty,lam,step)
        assert n==3 and num==18 and not capture
        norm,take,ang=g.color.obtain()
        nodes=g.quota.points(n);B=len(z);N=len(nodes)
        assert B==7164 and N==4
        gram=cp.empty((B,40));raw=cp.empty(1)
        history=cp.zeros((B,53));record=cp.empty((B,4))
        for j in range(num+1):
            pace(cp)
            norm(((B+1)//2,),(64,),(z,glass,nodes,ang,np.int32(B),np.int32(N),gram,np.int32(0),raw))
            take(((B+63)//64,),(64,),(z,glass,gram,history,np.int32(B),np.int32(j==0),np.int32(j==num),
                     np.float64(penalty),np.float64(lam),np.float64(step)))
            if j==0:gpu()(((B+63)//64,),(64,),(z,glass,history,np.int32(B),record))
        capture['refract']=record.get()
        return history
    wrapper=SimpleNamespace(cp=cp,propose=g.propose,funnel=g.color.bind(g.funnel,evaluate=evaluate))
    return wrapper,capture

def solve(name='r3refract',start='0',end='1'):
    d=plan(name);wrapper,capture=setup()
    for r in d['rows'][int(start):int(end)]:
        code=r['key'];tag=name+'5_'+code
        path=ab.path(tag);f=path.with_suffix('.npz')
        if path.exists():
            old=ab.get(tag)
            assert old['file']==ab.h(f) and old['plan']==ab.h(ab.path(name+'_plan'))
            print('reuse',code);continue
        capture.clear()
        b,meta=ab.device_trial(wrapper,5,code[-3:],r['seed'])
        b.update(capture)
        # Consult the original arrays only after the solver has returned.
        cmp='r3balance5_'+code
        old=ab.get(cmp)
        orig=ab.path(cmp).with_suffix('.npz')
        assert ab.h(orig)==old['file']and meta['device']==old['device']
        with np.load(orig)as x:
            for t in ('value','index','number','param','length'):assert np.array_equal(b[t],x[t])
            mask=b['refract'][:,1]>0
            assert np.all(x['loss0'][mask]==1.e21)
            assert np.array_equal(x['loss0'][~mask],b['loss0'][~mask])
        np.savez_compressed(f,**b)
        meta.update(file=ab.h(f),plan=ab.h(ab.path(name+'_plan')),control=old['file'],
            altered=int(mask.sum()),returned=int(sum(mask&(b['loss0']<1.e15))))
        ab.put(tag,meta)
        print(code,meta['altered'],meta['returned'],meta['best'],meta['best_glass'])

if __name__=='__main__':
    dict(freeze=freeze,solve=solve)[sys.argv[1]](*sys.argv[2:])
