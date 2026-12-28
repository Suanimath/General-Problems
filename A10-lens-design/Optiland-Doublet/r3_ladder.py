"""Exact path budgeting: concentrate dense correction steps on plausible shapes."""
import r3_fastpupil as fp
from r3_slope_compare import reconstruct,FINAL
from r3_physical import *


def finish(x,g,option):
    # A 3e-6 mm focal reserve is the original solver. Move closer to
    # the allowed upper endpoint only in the two labelled focal arms.
    assert 0<=option<4 and x.shape==(112,9) and g.shape==(112,2,3)
    if option>=2:x[:,8]=1.-2.e-10
    parts=((112,4),(24,8),(8,14))if option%2 else((112,7),)
    assert sum(b*(1+l)for b,l in parts)==896
    keys=np.arange(112);material={}
    for start,(b,l)in enumerate(parts):
        assert len(keys)==b
        idx=cp.asarray(keys)
        z=cp.ascontiguousarray(x[idx]);glass=cp.ascontiguousarray(g[idx])
        state=fp.flow(z,glass,l,0,1500.,1.e-8,.08)
        x[idx]=z
        cost=state[:,9].get()
        material['keys'+str(start)]=keys
        material['merit'+str(start)]=cost
        if start+1<len(parts):
            keys=keys[np.argsort(cost,kind='stable')[:parts[start+1][0]]]
            assert np.max(cost[np.argsort(cost)[:len(keys)]])<1.e16
    return material


def rank(x,g,arrays,option):
    y=x.copy()
    t=time.monotonic()
    hist=finish(y,g,option)
    z,r,v,ok=full_gpu(y,arrays['pair'])
    fall=arrays['live']&(arrays['v']<=0.)&((~ok)|(v>0.)|(r>arrays['c']))
    z[fall]=arrays['pre'][fall];r[fall]=arrays['c'][fall]
    v[fall]=arrays['v'][fall];ok[fall]=True
    eligible=ok&(v<=0.)
    assert eligible.any()
    sel=int(np.argmin(np.where(eligible,r,np.inf)))
    hist.update(z=z,r=r,v=v,ok=ok,fall=fall)
    result=dict(method=option,index=sel,score=float(r[sel]),seconds=time.monotonic()-t,
            count=int(eligible.sum()),reverted=int(fall.sum()),efl=100.+float(z[sel,8]))
    return hist,result


def run(label='r3ladder',source='r3bank7',keys='all'):
    codes=['%d%d%d'%(i,j,k)for i in range(2)for j in range(2)for k in range(4)]
    if keys!='all':codes=keys.split(',')
    kernel=sha256(fp.source().encode()).hexdigest()
    for r,code in enumerate(codes):
        input_name=source+'_'+code
        src,arrays=reconstruct(source,code)
        assert src['device']==cp.cuda.runtime.getDeviceProperties(0)['name'].decode()and kernel==src['kernel']
        out=Path('runs/'+label+'_'+code+'.npz')
        if out.with_suffix('.json').exists():
            d=read(out.with_suffix('.json'))
            assert d['file']==sha256(out.read_bytes()).hexdigest()and d['source']==src['file']and d['kernel']==kernel
            print('reuse',code)
            continue
        x=cp.asarray(arrays['pre']);g=cp.asarray(G[arrays['pair']])
        for n,l,*p in FINAL[:-1]:fp.flow(x,g,l,n,*p)
        arrays['start']=x.get()
        trials=[]
        for k in np.roll(range(4),r%4):
            hist,item=rank(x,g,arrays,int(k))
            trials.append(item)
            for key,data in hist.items():arrays['p'+str(k)+'_'+key]=data
        with np.load('runs/'+input_name+'.npz')as a:
            alpha=np.argsort(a['sel']);beta=np.argsort(arrays['sel'])
            for ki,kj in (('z','z'),('r','score'),('v','viol'),('ok','valid')):
                assert np.array_equal(arrays['p0_'+ki][beta],a[kj][alpha],equal_nan=True),ki
        np.savez_compressed(out,**arrays)
        d=dict(code=code,source=src['file'],input=input_name,kernel=kernel,budget=src['budget'],
                 device=src['device'],file=sha256(out.read_bytes()).hexdigest(),
                 trials=sorted(trials,key=lambda v:v['method']))
        out.with_suffix('.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
        print(code,*[v['score']for v in d['trials']])


if __name__=='__main__':run(*sys.argv[1:])

