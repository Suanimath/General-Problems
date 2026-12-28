"""Run matched ray-coordinate projections on identical glass/direction draws."""
import r3_pivot as steer
import r3_mp_gpu as mp
from r3_physical import *
from scipy.stats import qmc


def source():return steer.source()+'\n'+Path('r3_pivot.cu').read_text()


@lru_cache(None)
def family():
    t=cp.RawModule(code=source(),options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    return t.get_function('project_rays')


def batch(g,par,s,mode,steps,kernel=family):
    N=len(par)
    assert g.shape==(N,2,3)and par.shape==(N,9)and s.shape==(N,4)
    assert all(u.flags.c_contiguous and u.dtype==np.float64 for u in (g,par,s))
    y=cp.asarray(par);L=cp.zeros((N,3));R=cp.zeros((N,13));flag=cp.zeros(N,cp.int32)
    f=kernel();pace(cp)
    f(((N+63)//64,),(64,),(cp.asarray(g),y,cp.asarray(s),np.int32(N),np.int32(mode),np.int32(steps),L,R,flag))
    return [q.get() for q in (y,L,R,flag)]


def starts(side,law,o,seed=23567):
    p=steer.reference()
    if side:p=p[:,::-1].copy()
    b=qmc.Sobol(d=12,seed=seed+side).random_base2(o)
    shift=np.random.default_rng(17*seed+side).random((len(p),12))
    for j in range(0,len(b),4):
        u=(b[j:j+4,None,:]+shift[None,:,:]).reshape(-1,12)
        u-=np.floor(u)
        y=steer.choice(u,side,law)
        i=np.arange(len(u),dtype=np.int32)
        yield p,i%len(p),i//len(p)+j,y,np.ascontiguousarray(u[:,8:])


def test(tag='r3pivotGpuTest'):
    start=time.monotonic();records=[]
    for side in (0,1):
        p,i,_,y,s=next(starts(side,1,1))
        g=G[p[i]]
        for m in range(4):
            a,b,c,f=batch(g,y,s,m,12)
            aa,bb,cc,ff,_=steer.pivot(g,y,s,m,12)
            good=(f==1)&(ff==1)
            err=float(np.max(abs(c[good]-cc[good])/(1.+abs(cc[good]))))
            diff=int(np.sum(f!=ff))
            info=dict(side=side,mode=m,n=len(y),success=int(good.sum()),error=err,disagree=diff)
            print(info)
            records.append(info)
            assert err<2.e-7 and diff==0
    info=dict(kernel=sha256(source().encode()).hexdigest(),gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
              tests=records,seconds=time.monotonic()-start)
    Path('runs/'+tag+'.json').write_text(json.dumps(info,indent=2)+'\n')


def generate(side,law,o,mode,seed,steps):
    result=[];hist=np.zeros(6,int);t=time.monotonic()
    for p,i,j,y,s in starts(side,law,o,seed):
        q,L,c,f=batch(G[p[i]],y,s,mode,steps)
        ok=f==1
        hist+=np.bincount(f+4,minlength=6)
        result.append([q[ok],L[ok],c[ok],i[ok],j[ok]])
    a=dict(zip(['param','length','value','index','number'],[np.concatenate(x) for x in zip(*result)]))
    d=dict(order=side,power=o,law=law,mode=mode,seed=seed,steps=steps,rho=6.25,pairs=digest(p),
           trials=int(hist.sum()),candidates=int(hist[5]),histogram=hist.tolist(),generate_s=time.monotonic()-t)
    assert hist[5]==len(a['index']) and hist.sum()==len(p)*(1<<o)
    return p,a,d


def run(tag='r3pv',o=4,methods='0123',laws='01',side='01',cap=8192,seed=23567,steps=12):
    start=time.monotonic();kernel=sha256(source().encode()).hexdigest()
    for order in map(int,side):
        for law in map(int,laws):
            for mode in map(int,methods):
                title=tag+'_'+str(order)+str(law)+str(mode)
                path=Path('runs/'+title+'.npz')
                if path.with_suffix('.json').exists():
                    q=read(path.with_suffix('.json'))
                    assert (q['power'],q['seed'],q['steps'],q['screen_cap'],q['source'])==(o,seed,steps,cap,kernel)
                    assert sha256(path.read_bytes()).hexdigest()==q['file']
                    print('reuse',title);continue
                p,a,d=generate(order,law,o,mode,seed,steps)
                n=d['candidates']
                print(title,d['trials'],n,d['histogram'])
                # Uniform subsample without consulting a spot score. All
                # arms must meet both the proposal and the scoring quota.
                assert n>=cap>=512
                which=np.sort(np.random.default_rng(seed+671).choice(n,cap,replace=False))
                a={k:x[which] for k,x in a.items()}
                r=mp.refit(p,a)
                np.savez_compressed(path,**a)
                d.update(**r,tag=title,screen_cap=cap,file=sha256(path.read_bytes()).hexdigest(),
                   source=kernel,device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
                path.with_suffix('.json').write_text(json.dumps(d,indent=2)+'\n')
                print(title,d['best'],d['best_glass'],r['finite'],r['eligible'],round(time.monotonic()-start,3))


if __name__=='__main__':
    if len(sys.argv)==1:test()
    else:run(*sys.argv[1:2],*map(int,sys.argv[2:3]),*sys.argv[3:6],*map(int,sys.argv[6:]))

