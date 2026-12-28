"""Predeclare independent physical starts. Compare equal-ray outcomes and latency.

No identities, prescriptions or scores are used to select any of the seeds.
All three arms pay for the full forward proposal procedure. The current
candidate arrays are not shared across arm executions.
"""
from pathlib import Path
from hashlib import sha256
import json,sys,itertools,random,time


def read(path):return json.loads(Path(path).read_text())


def digest(path):return sha256(Path(path).read_bytes()).hexdigest()


def make():
    keys=[b+s+l+m for b,s,l,m in itertools.product('01','01','01','0123')]
    rng=random.Random(96371)
    trials=rng.sample(range(1000000,2100000000),len(keys))
    assert len(set(trials))==len(keys)
    rng.shuffle(keys)
    perm=list(map(''.join,itertools.permutations('057')))
    rows=[]
    for j,(k,r)in enumerate(zip(keys,trials)):
        if j%len(perm)==0:rng.shuffle(perm)
        rows.append(dict(tag=k,seed=r,order=perm[j%len(perm)]))
    return dict(trials=rows,slots=25919136,roots=394272,limit=15.,hit=.00430065,delta=1.e-9,policy=
        'Two attempts per orientation, law and projection. Warm all arms once, then interleave. '
        'Report all scores. Separate time cutoff treats any late return as a miss, including pauses.')


def fingerprint():
    src='r3_race.py r3_pivot_gpu.py r3_pivot.py r3_mp_gpu.py r3_meritpath.cpp r3_pivot.cpp r3_pivot.cu r3_dispersion.cpp r3_fastpupil.py r3_fastrule.cu r3_focusbank.py r3_physical.py r3_shell.cpp r3_shell.cu r3_sweep.py r3_dense.cu model.cpp r3_rearfit.py r3_race_eval.py r3_bank_eval.py r3_mp_eval.py runs/r3bankCheck.json runs/r3ordered.npz'.split()
    return {k:digest(k)for k in src}


def freeze(label):
    path=Path('runs/'+label+'_plan.json')
    d=dict(make(),fingerprint=fingerprint())
    if path.exists():assert read(path)==d
    else:path.write_text(json.dumps(d,indent=2)+'\n')
    print('planned',len(d['trials']),digest(path))


def compute(k,method,seed):
    import r3_focusbank as fb
    import r3_pivot_gpu as prop
    import numpy as np
    from cupy import cuda
    cuda.Stream.null.synchronize()
    t=time.perf_counter()
    side,law,mode=map(int,k[-3:])
    if method=='0':
        p,a,d=prop.generate(side,law,5,mode,seed,12)
        n=d['candidates']
        assert n>=4096
        which=np.sort(np.random.default_rng(seed+671).choice(n,4096,replace=False))
        a={s:x[which]for s,x in a.items()}
        d.update(prop.mp.refit(p,a),screen_cap=4096)
    else:
        which=int(method)
        p,a,d=fb.nested(k[-3:],seed,fb.budget(which)['n'])
        d.update(fb.fit(p,a,which))
    cuda.Stream.null.synchronize()
    d['seconds']=time.perf_counter()-t
    d['device']=cuda.runtime.getDeviceProperties(0)['name'].decode()
    if method=='0':d['source']=sha256(prop.source().encode()).hexdigest()
    else:
        d.update(rule=which,kernel=sha256(fb.fp.source().encode()).hexdigest(),nodes=fb.nodes_hash(which))
    return d,a


def perform(label='r3race',start='0',end='32'):
    import numpy as np
    import r3_focusbank as fb
    cfg=read('runs/'+label+'_plan.json')
    assert cfg==dict(make(),fingerprint=fingerprint())
    rules=read('runs/r3bankCheck.json')
    for k in '057':
        d,a=compute('000',k,23567)
        print('warmup',k,d['seconds'])
    del d,a
    for t in cfg['trials'][int(start):int(end)]:
        key=t['tag']
        root=Path('runs/'+label+'_'+key+'.json')
        if root.exists():
            saved=read(root)
            assert saved['trial']==t
            for n,h in saved['digests'].items():assert digest('runs/'+n)==h
            print('reused',key);continue
        results={};times={}
        for arm in t['order']:
            d,a=compute(key,arm,t['seed'])
            assert d['trials']==cfg['roots']
            if arm!='0':
                assert d['budget']['total']==cfg['slots']
                assert d['kernel']==rules['kernel']
                assert all(d['nodes']==v['digest']for v in rules['tests']if str(v['k'])==arm)
            results[arm]=(d,a);times[arm]=d['seconds']
        compare=results['0'][1]
        assert results['0'][0]['source']==rules['proposal']
        for j in ('value','index','length','number','param'):
            for k in '57':assert np.array_equal(compare[j],results[k][1][j][:4096])
            assert np.array_equal(results['5'][1][j],results['7'][1][j][:8192])
        doc=dict(trial=t,digests={},seconds=times,winners={})
        for k in '057':
            d,a=results[k];name=label+k+'_'+key
            f=Path('runs/'+name+'.npz')
            np.savez_compressed(f,**a)
            d.update(tag=name,file=digest(f))
            if k!='0':
                d.update(input=results['0'][0]['file'],source=results['0'][0]['tag'])
            u=f.with_suffix('.json')
            u.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
            doc['digests'][f.name]=d['file'];doc['digests'][u.name]=digest(u)
            doc['winners'][k]=d['best']
        root.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
        print(key,t['order'],*[round(times[k],3)for k in '057'],*[round(doc['winners'][k],10)for k in '057'])


if __name__=='__main__':
    if sys.argv[1:2]==['freeze']:freeze(sys.argv[2])
    else:perform(*sys.argv[1:])

