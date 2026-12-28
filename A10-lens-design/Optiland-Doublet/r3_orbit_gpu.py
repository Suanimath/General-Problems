"""Unrestricted entrance curvature with a physical aperture at sphere 1."""
import r3_orbit as seed
import r3_curved_gpu as bridge
import r3_pivot_gpu as proj
from r3_pivot_gpu import cp,mp,qmc
from r3_glass import *
from hashlib import sha256


def source(wide=0):
    return seed.core(wide)+'\n'+Path('r3_pivot.cu').read_text()


@lru_cache(None)
def kernel(wide=0):
    t=cp.RawModule(code=source(wide),options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    return t.get_function('project_rays')


def starts(side,law,o,number,sign,wide):
    p=seed.pv.reference()
    if side:p=p[:,::-1].copy()
    b=qmc.Sobol(d=12,seed=number+side).random_base2(o)
    shift=np.random.default_rng(17*number+side).random((len(p),12))
    for j in range(0,len(b),4):
        u=(b[j:j+4,None,:]+shift[None,:,:]).reshape(-1,12)
        u-=np.floor(u)
        a=seed.choice(u,side,law,sign,wide)
        i=np.arange(len(u),dtype=np.int32)
        yield p,i%len(p),i//len(p)+j,a,np.ascontiguousarray(u[:,8:])


def build(side,law,o,mode,sign,wide,number,steps,cap,only_sign=False):
    parts=[];hist=np.zeros(6,int);t=time.monotonic();negative=0
    for p,i,j,y,s in starts(side,law,o,number,sign,wide):
        q,L,c,f=proj.batch(G[p[i]],y,s,mode,steps,lambda:kernel(wide))
        hist+=np.bincount(f+4,minlength=6)
        ok=f==1
        negative+=int((c[ok,0]<0).sum())
        if only_sign:ok&=(c[:,0]<0.)==bool(sign)
        parts.append([q[ok],L[ok],c[ok],i[ok],j[ok]])
    a=dict(zip(['param','length','value','index','number'],[np.concatenate(x) for x in zip(*parts)]))
    d=dict(order=side,power=o,law=law,mode=mode,seed=number,steps=steps,rho=6.25,pairs=proj.digest(p),
      trials=int(hist.sum()),candidates=int(hist[5]),histogram=hist.tolist(),generate_s=time.monotonic()-t,sign=sign,
      negative=negative,wide=wide,stop=0,screen_cap=cap,only_sign=bool(only_sign),source=sha256(source(wide).encode()).hexdigest())
    n=len(a['index'])
    assert hist[5]>=n>=cap>=512,(d,n)
    idx=np.sort(np.random.default_rng(number+671).choice(n,cap,replace=False))
    return p,{k:x[idx]for k,x in a.items()},d


def run(tag='r3orbit',o=5,modes='01',widths='01',sides='01',signs='01',cap=4096,law=1,number=23567,steps=12):
    t=time.monotonic();test=read('runs/r3curvedGpu.json')
    assert test['source']==sha256(bridge.source().encode()).hexdigest()
    assert test['readout']==sha256(bridge.full_source().encode()).hexdigest()
    for side in map(int,sides):
        for wide in map(int,widths):
            for sign in map(int,signs):
                for mode in map(int,modes):
                    title=tag+'_'+''.join(map(str,(side,wide,sign,mode)))
                    path=Path('runs/'+title+'.npz')
                    if path.with_suffix('.json').exists():
                        d=read(path.with_suffix('.json'))
                        assert d['file']==sha256(path.read_bytes()).hexdigest() and d['power']==o
                        assert d['seed']==number and d['steps']==steps and d['law']==law and d['screen_cap']==cap
                        assert d['source']==sha256(source(wide).encode()).hexdigest()
                        print('reuse',title);continue
                    p,a,d=build(side,law,o,mode,sign,wide,number,steps,cap)
                    print(title,d['trials'],d['candidates'],d['negative'])
                    r=mp.refit(p,a,512,bridge.flow,bridge.focus,0)
                    np.savez_compressed(path,**a)
                    d.update(**r,tag=title,file=sha256(path.read_bytes()).hexdigest(),
                        normal=test['source'],dense_kernel=test['readout'],device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
                    path.with_suffix('.json').write_text(json.dumps(d,indent=2)+'\n')
                    print(title,d['best'],d['best_glass'],a['z'][0,0],r['eligible'],round(time.monotonic()-t,2))


if __name__=='__main__':run(*sys.argv[1:2],*map(int,sys.argv[2:3]),*sys.argv[3:7],*map(int,sys.argv[7:]))

