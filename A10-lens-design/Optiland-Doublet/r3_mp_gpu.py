"""GPU synthesis of candidate prescriptions by exact finite-ray moments.
Only the explicit target calibration option requires an input lens."""
import r3_aimcolor as invert
from r3_physical import *
from scipy.stats import qmc
from r3_glass import catalog


def source():
    return '\n'.join(Path(f).read_text()for f in ['r3_meritpath.cpp','r3_dispersion.cpp','r3_meritpath.cu'])


@lru_cache(None)
def family():
    return cp.RawModule(code=source(),options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))


def storage(n):
    return (cp.zeros((n,3,13)),cp.empty((n,9)),cp.empty(n,cp.int32),cp.empty(n,cp.int32))


def test(tag='r3mpGpuTest'):
    p=invert.reference();t0=time.monotonic();rows=[]
    f=family().get_function('one_ray')
    for side in (0,1):
        U=qmc.Sobol(d=9,seed=8211+side).random_base2(16)
        pair=p[(U[:,8]*len(p)).astype(int)]
        if side:pair=pair[:,::-1].copy()
        g=G[pair]
        n=len(pair);s=np.random.default_rng(341551+side).random((n,4))
        for law,mode in ((0,0),(1,1),(2,2)):
            par=invert.choice(U,side,law)
            z,c,d=invert.aim(g,par,s,mode)
            y,dbg,a=invert.generate(g,z)
            out,x,b,l=storage(n)
            pace(cp)
            f(((n+63)//64,),(64,),(cp.asarray(g),cp.asarray(par),cp.asarray(s),np.int32(n),np.int32(mode),out,x,b,l))
            y2=out.get();b=b.get();l=l.get();x=x.get()
            parerr=np.max(abs(z-x))
            ok=(a==b)&(a>0)
            err=float(np.max(abs(y2[ok]-y[ok])/(1+abs(y[ok]))))
            row=dict(order=side,law=law,aim=mode,total=n,positive=int((b>0).sum()),disagreement=int((a!=b).sum()),
                steer_disagreement=int((l!=c).sum()),parameter=float(parerr),root_error=err)
            rows.append(row)
            print(row)
            assert np.array_equal(a,b)and np.array_equal(l,c)and err<1.e-7 and parerr<1.e-10
    doc=dict(kernel=sha256(source().encode()).hexdigest(),device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
             seconds=time.monotonic()-t0,checks=rows)
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=2)+'\n')


def draw(P,o,law,mode,order,rho=6.25,seed=23567):
    # Each pair sees the same number of randomised low-discrepancy points.
    n=len(P);t=time.monotonic()
    base=qmc.Sobol(d=12,seed=seed+order).random_base2(o)
    shift=np.random.default_rng(17*seed+order).random((n,12))
    v=np.zeros(6);v[:2]=rho,100.999997
    if law==2:
        key='r3match6_w4'if order else'r3match6_w0'
        v[2:]=invert.forward(*invert.data(key),rho)[-1]
    q,h,z,glass=map(cp.asarray,(base,shift,v,G[P]))
    f=family().get_function('quasi')
    out=[];counts=np.zeros(9,int);changed=0
    assert len(P)>=1 and 0<=law<3 and 0<=mode<3
    for j in range(0,len(base),8):
        size=min(8,len(base)-j)*n
        rows,used,c,a=storage(size)
        pace(cp)
        f(((size+63)//64,),(64,),(glass,np.int32(n),q,h,np.int32(j),np.int32(size),z,np.int32(order),np.int32(law),
                     np.int32(mode),rows,used,c,a))
        result=c.get()
        counts+=np.bincount(result+5,minlength=9);changed+=int(a.sum().get())
        i,k=np.where(result[:,None]>np.arange(3)[None,:])
        if not len(i):continue
        out.append((rows[i,k].get(),used[i].get(),(i%n).astype(np.int32),(j+i//n).astype(np.int32),k.astype(np.int32)))
    value,param,index,drawid,root=[np.concatenate(v)for v in zip(*out)]
    assert counts.sum()==n*len(base) and counts[6:]@np.arange(1,4)==len(value)
    doc=dict(order=order,power=o,law=law,mode=mode,rho=rho,seed=seed,
          trials=int(n*len(base)),steered=int(changed),histogram=counts.tolist(),candidates=len(value),
          generate_s=time.monotonic()-t,target=v.tolist())
    return dict(value=value,param=param,index=index,number=drawid,root=root),doc


def refit(P,data,number=512,update=steps,detector=full_gpu,stop=10):
    value=data['value']
    p=P[data['index']]
    t=time.monotonic();cost=[]
    for j in range(0,len(p),4096):
        z=cp.asarray(value[j:j+4096,:9].copy());g=cp.asarray(G[p[j:j+4096]])
        state=update(z,g,0,(3,3),.75,.45,2.2)
        cost.append(state[:,9].get())
    ranking=np.concatenate(cost)
    chosen=np.argsort(ranking,kind='stable')[:number]
    assert len(chosen)==number and ranking[chosen[-1]]<1.e16
    y=cp.asarray(value[chosen,:9]);q=cp.asarray(G[p[chosen]])
    t1=time.monotonic()
    for cfg in SCHEDULE:update(y,q,*cfg)
    m,c,v,live=detector(y,p[chosen])
    cost=np.where(live,c+np.maximum(0.,v)**2*1.e4,np.inf)
    kept=np.argsort(cost,kind='stable')[:32]
    assert np.isfinite(cost[kept]).all()
    glass=p[chosen[kept]];slot=np.full(len(kept),stop,np.int32)
    budget=[(2,4.,10),(3,20.,10),(4,500.,8),(5,4000.,6)]
    u,r,e=opt(m[kept],glass,slot,list(range(7)),budget,eps=3.e-6)
    k=np.argsort(r+np.maximum(e,0.)*2.e7,kind='stable')
    assert np.max(abs(u[:,8]-.999997))<2.e-9 and e[k[0]]<=0.
    data.update(cost=ranking,stage=chosen,dense=m,merit=c,v=v,live=live,sel=kept[k],z=u[k],pair=glass[k],r=r[k],viol=e[k])
    return dict(first=number,stages=SCHEDULE,polish=budget,eligible=int((e<=0.).sum()),best=float((r[k[0]]/20.)**2),
            best_glass=[names[t]for t in glass[k[0]]],raw=float(ranking[chosen[0]]/400.),
            rank_s=t1-t,opt_s=time.monotonic()-t1,finite=int((ranking<1.e16).sum()))


def run(tag='r3mp',o=8,method='01',laws='012',side='01'):
    t=time.monotonic()
    P=invert.reference()
    for order in map(int,side):
        Q=P if order==0 else P[:,::-1].copy()
        for law in map(int,laws):
            for mode in map(int,method):
                title=tag+'_'+str(order)+str(law)+str(mode)
                path=Path('runs/'+title+'.npz')
                if path.with_suffix('.json').exists():
                    q=read(path.with_suffix('.json'))
                    assert q['power']==o and q['pairs']==digest(Q)and q['source']==sha256(source().encode()).hexdigest()
                    assert sha256(path.read_bytes()).hexdigest()==q['file']
                    print('reuse',title);continue
                a,d=draw(Q,o,law,mode,order)
                print(title,d['trials'],d['candidates'],d['steered'],d['generate_s'])
                r=refit(Q,a)
                np.savez_compressed(path,**a)
                d.update(**r,tag=title,pairs=digest(Q),file=sha256(path.read_bytes()).hexdigest(),
                         source=sha256(source().encode()).hexdigest(),device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
                path.with_suffix('.json').write_text(json.dumps(d,indent=2)+'\n')
                print(title,d['best'],d['best_glass'],r['finite'],r['eligible'],round(time.monotonic()-t,3))


if __name__=='__main__':
    if sys.argv[1:2]==['test']:test()
    else:run(*sys.argv[1:2],*map(int,sys.argv[2:3]),*sys.argv[3:])

