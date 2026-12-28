"""Reinvest half of an 8-direction Sobol budget in colour continuation."""
import r3_neighbor as engine
import r3_quota_gpu as quota
import r3_colour_gpu as color
import r3_pivot_gpu as pv
from r3_physical import *


def kernel():
    return pv.source()+r'''
extern "C" __global__ void project_other(const double*g,double*z,double*len,
             int n,int mode,int steps,double*out,int*flag){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)flag[i]=pivot::solve(g+6*i,z+9*i,len+3*i,out+13*i,mode,steps,nullptr);
}
'''


@lru_cache(None)
def project():
    mod=cp.RawModule(code=kernel(),options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    return mod.get_function('project_other')


def onward(g,a,mode):
    index,number=a['index'],a['number']
    donors=engine.neighbours(g,index,number)
    q=np.tile(np.arange(len(g),dtype=np.int32),4)
    v=np.repeat(np.arange(4,8,dtype=np.int32),len(g))
    assert np.all(v==number[donors]+4)and np.all(q!=index[donors])
    count=len(q)
    z=cp.asarray(a['param'][donors]);L=cp.asarray(a['length'][donors])
    out=cp.zeros((count,13));flag=cp.zeros(count,cp.int32)
    f=project()
    pace(cp)
    f(((count+63)//64,),(64,),(cp.asarray(g[q]),z,L,np.int32(count),np.int32(mode),np.int32(12),out,flag))
    states=flag.get();ok=states==1
    added=dict(index=q[ok],number=v[ok],param=z.get()[ok],length=L.get()[ok],value=out.get()[ok])
    return added,donors,states


def propose(code,seed,transport):
    side,law,mode=map(int,code)
    p,a,d=pv.generate(side,law,2 if transport else 3,mode,seed,12)
    if transport:
        b,donor,flags=onward(G[p],a,mode)
        d.update(pilot=d['histogram'],moved=np.bincount(flags+4,minlength=6).tolist(),
                 donors=engine.checkbytes(donor),flags=engine.checkbytes(flags))
        d['histogram']=(np.array(d['pilot'])+d['moved']).tolist()
        a={k:np.concatenate((a[k],b[k]))for k in engine.KEYS}
        d.update(trials=sum(d['histogram']),candidates=len(a['index']))
    assert d['trials']==98568 and d['candidates']==d['histogram'][5]
    d.update(pool=engine.checkbytes(np.stack([a['number'],a['index']])),
        breadth=int(len(np.unique(a['index']))),first_draw=int((a['number']<4).sum()))
    return p,a,d


funnel=color.bind(quota.funnel,SIZES=engine.SIZES)


def trial(k,code,seed,quick=False):
    cp.cuda.Stream.null.synchronize()
    t=time.perf_counter()
    p,a,d=propose(code,seed,k>=2)
    ix=engine.select(a,k,seed)
    b={key:a[key][ix]for key in engine.KEYS}
    t1=time.perf_counter()
    if not quick:
        d.update(quota.refit(p,b,128)if k==0 else funnel(p,b,k))
    cp.cuda.Stream.null.synchronize()
    elapsed=time.perf_counter()-t
    d.update(arm=k,shortlist=int(len(ix)),unique=int(len(np.unique(b['index']))),
             seconds=elapsed,proposal_seconds=t1-t,parts=engine.slots(k))
    return d,b


def run(label,begin='0',end='32',pilot=False):
    spec=engine.readfile('runs/r3quotaCheck.json')
    assert quota.identity()==spec['identity']
    if pilot:
        jobs=[dict(key=k,order='0123',seed=23567)for k in begin.split(',')]
    else:
        plan=engine.readfile('runs/'+label+'_plan.json')
        assert plan['sources']==engine.fingerprint()
        jobs=plan['rows'][int(begin):int(end)]
        # Warm the four algorithms, including both CUDA compilation paths.
        for k in range(4):trial(k,'000',engine.SEED)
        print('warm')
    for row in jobs:
        key=row['key'];code=key[-3:]
        root=Path('runs/'+label+'_'+key+'.json')
        if root.exists():
            old=engine.readfile(root)
            assert old['trial']==row
            for f,h in old['files'].items():assert engine.filehash('runs/'+f)==h
            print('reuse',key)
            continue
        results={}
        for arm in row['order']:
            d,b=trial(int(arm),code,row['seed'])
            results[arm]=d,b
            print(key,arm,d['candidates'],d['breadth'],d['unique'],d['best'],round(d['seconds'],3))
        files={}
        for v,w in ('01','23'):
            assert all(results[v][0][a]==results[w][0][a]for a in ('pairs','histogram','pool'))
        for k,(d,b)in results.items():
            path=Path('runs/'+label+k+'_'+key+'.npz')
            np.savez_compressed(path,**b)
            d.update(file=engine.filehash(path),optical=spec['identity'],transfer=sha256(kernel().encode()).hexdigest(),
                device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),code=code)
            files[path.name]=d['file']
            path=path.with_suffix('.json')
            path.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
            files[path.name]=engine.filehash(path)
        record=dict(trial=row,files=files)
        root.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='pilot':run(sys.argv[2],sys.argv[3],pilot=True)
    elif sys.argv[1]=='count':
        for code in sys.argv[2].split(','):
            d,b=trial(3,code,engine.SEED,True)
            print(code,d['first_draw'],d['candidates'],d['breadth'],d['unique'],d['proposal_seconds'])
    else:run(*sys.argv[1:])

