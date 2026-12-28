"""Equal forward-position quotas at one-half and one-quarter of the original run."""
from r3_physical import *
import r3_colour_gpu as color
import r3_focusbank as bank
import r3_fastpupil as fp
import r3_spectraloptics as sp
import r3_mp_gpu as original
import inspect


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
    kept=np.argsort(cost,kind='stable')[:number//16]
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


def original_check():
    assert inspect.getsource(original.refit).replace('[:32]','[:number//16]')==inspect.getsource(refit)
    for attr in ('G','cp','SCHEDULE','opt','np','steps','full_gpu'):
        assert original.refit.__globals__[attr] is refit.__globals__[attr]
    assert refit.__defaults__==original.refit.__defaults__


SIZES={2:(10563,3951,1733,224,48),4:(9767,1930,597,80,16)}
STEPS=(3,7,9)


@lru_cache(None)
def rule(i):
    return sp.table('C'+str(i),'r3twelve' if i==3 else 'r3cauchy')


@lru_cache(None)
def points(i):
    t=rule(i)
    assert t.shape[0]==3 and t.shape[2]==4
    return cp.asarray(t.reshape(t.shape[1],12))


evaluate=color.bind(color.spectral,points=points)


def identity():
    original_check()
    return dict(algorithm=sha256(Path(__file__).read_bytes()).hexdigest(),
        rules=sha256(b''.join(rule(i).tobytes()for i in STEPS)).hexdigest(),
        kernel=sha256(color.source().encode()).hexdigest(),proposal=sha256(bank.proposal.source().encode()).hexdigest(),
        physics=sha256(fp.source().encode()).hexdigest(),control=sha256(inspect.getsource(refit).encode()).hexdigest())


def slots(factor,arm):
    if arm=='b':
        parts=[4096//factor*81,512//factor*(19*81+20*180+14*180),512//factor*9270,
                32//factor*9*(sum(11*j*len(grid(k)[0])for k,j in ((2,10),(3,10),(4,8),(5,6)))+515)]
    else:
        sizes=SIZES[factor]
        parts=[sizes[i]*(s[0]+1)*3*rule(k).shape[1]for i,(s,k)in enumerate(zip(SCHEDULE,STEPS))]
        terminal=sum((j+1)*3*len(fp.table(a))for a,j,*_ in bank.FINAL)
        parts+=[sizes[3]*9270,sizes[4]*(terminal+9270)]
    assert factor*sum(parts)==25919136
    return parts


def check(label='r3quotaCheck'):
    sign=identity()
    Z=[];G0=[]
    for key in sp.lists()[0]:
        z,i,s=load(key);assert s==10
        Z.append(z);G0.append(G[i])
    tests=[]
    for i in STEPS:
        y=rule(i)
        h=np.stack([sp.normal(z,g,y)for z,g in zip(Z,G0)])
        m=evaluate(cp.asarray(np.stack(Z)),cp.asarray(np.stack(G0)),0,i,.75,.45,2.2,True).get()
        p,q=np.tril_indices(8)
        d=np.sqrt(np.diagonal(h,axis1=1,axis2=2))
        err=np.max(abs(h[:,p,q]-m[:,:36])/(d[:,p]*d[:,q]))
        assert np.all(m[:,39]==1.) and err<1.e-9
        tests.append(dict(k=i,n=3*y.shape[1],error=float(err),count=len(h)))
        print(tests[-1])
    quotas={str(n)+u:slots(n,u)for n in SIZES for u in 'bn'}
    print(quotas)
    Path('runs/'+label+'.json').write_text(json.dumps(dict(identity=sign,tests=tests,quotas=quotas),indent=2)+'\n')


def funnel(p,a,k):
    n,m,b,d,h=SIZES[k]
    x=cp.asarray(a['value'][:,:9].copy());g=p[a['index']]
    assert len(x)==n
    seq=np.arange(n)
    for i,(target,key,stage)in enumerate(zip((m,b,d),STEPS,SCHEDULE)):
        j,_,*args=stage
        state=evaluate(x,cp.asarray(G[g[seq]]),j,key,*args)
        loss=state[:,9].get()
        top=np.argsort(loss,kind='stable')[:target]
        assert np.max(loss[top])<1.e16
        seq=seq[top];x=cp.ascontiguousarray(x[top])
        a['loss'+str(i)]=loss;a['kept'+str(i)]=seq
    w,c,v,live=full_gpu(x,g[seq])
    score=np.where(live,c+np.maximum(0.,v)**2*1.e4,np.inf)
    sel=np.argsort(score,kind='stable')[:h]
    assert np.isfinite(score[sel]).all()
    y=cp.asarray(w[sel]);glass=g[seq[sel]]
    t=cp.asarray(G[glass])
    for grid0,j,*args in bank.FINAL:fp.flow(y,t,j,grid0,*args)
    z,r,e,ok=full_gpu(y,glass)
    fall=live[sel]&(v[sel]<=0.)&((~ok)|(e>0.)|(r>c[sel]))
    z[fall]=w[sel][fall];e[fall]=v[sel][fall];r[fall]=c[sel][fall];ok[fall]=True
    use=ok&(e<=0.)
    order=np.argsort(np.where(use,r,np.inf),kind='stable')
    assert use[order[0]]and np.max(abs(z[:,8]-.999997))<2.e-9
    a.update(dense=w,merit=c,v=v,live=live,sel=sel[order],z=z[order],pair=glass[order],score=r[order],
        valid=ok[order],viol=e[order],reverted=fall[order])
    return dict(limits=list(SIZES[k]),eligible=int(use.sum()),best=float(r[order[0]]),
          best_glass=[names[j]for j in glass[order[0]]],reverted=int(fall.sum()))


def select(code,seed,k,arm):
    if arm=='n':
        p,a,d=bank.nested(code,seed,10570)
        return p,{h:q[:SIZES[k][0]] for h,q in a.items()},d
    side,law,mode=map(int,code)
    p,a,d=bank.proposal.generate(side,law,5,mode,seed,12)
    f=np.sort(np.random.default_rng(seed+671).choice(d['candidates'],4096,replace=False))
    original=np.sort(np.random.default_rng(seed+679).permutation(4096)[:4096//k])
    return p,{h:q[f[original]]for h,q in a.items()},d


def run(label='r3quota',codes='all',order='2b2n4b4n'):
    check=read('runs/r3quotaCheck.json')
    assert check['identity']==identity()
    keys=[r['tag'].split('_')[-1]for r in read('runs/r3pv_audit.json')] if codes=='all'else codes.split(',')
    seq=[order[i:i+2] for i in range(0,len(order),2)]
    for j,code in enumerate(keys):
        ref='r3bank7_'+code
        base=read('runs/'+ref+'.json')
        for setting in np.roll(seq,j%len(seq)):
            k=int(setting[0]);arm=setting[1]
            name=label+setting+'_'+code
            f=Path('runs/'+name+'.npz');meta=f.with_suffix('.json')
            if meta.exists():
                r=read(meta)
                assert r['input']==base['file']and r['file']==sha256(f.read_bytes()).hexdigest()
                assert r['identity']==check['identity']and r['parts']==check['quotas'][setting]
                print(name,'reuse');continue
            cp.cuda.Stream.null.synchronize()
            t=time.monotonic()
            p,a,d=select(code,base['seed'],k,arm)
            d.update(refit(p,a,512//k)if arm=='b'else funnel(p,a,k))
            cp.cuda.Stream.null.synchronize()
            elapsed=time.monotonic()-t
            assert all(d[h]==base[h]for h in ('order','seed','law','mode','steps','pairs','trials','histogram'))
            ix=np.sort(np.random.default_rng(base['seed']+679).permutation(4096)[:4096//k]) if arm=='b'else np.arange(SIZES[k][0])
            with np.load('runs/'+ref+'.npz')as r:
                for q in ('index','number','value','param','length'):assert np.array_equal(a[q],r[q][ix])
            np.savez_compressed(f,**a)
            d.update(tag=name,input=base['file'],device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
                   ref=ref,file=sha256(f.read_bytes()).hexdigest(),identity=check['identity'],
                   setting=str(setting),parts=check['quotas'][setting],seconds=elapsed)
            assert d['device']==base['device']
            meta.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
            print(name,d['best'],d['eligible'],round(elapsed,3))


if __name__=='__main__':
    if len(sys.argv)==1:check()
    else:run(*sys.argv[1:])

