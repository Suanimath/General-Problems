"""Reinvest ray paths in broad exploration before dense evaluation.

Each cell pays for generating the same catalogue and same 32 initial
directions per glass. The baseline random shortlist is nested in the new
one without consulting any score. Both end in the locked evaluator.
"""
import r3_fastpupil as fp
import r3_pivot_gpu as proposal
import r3_sept as sept
from r3_physical import *


DENSE,FINALISTS=512,112
FINAL=(((6,6),11,12.,.002,1.5),((9,9),9,120.,1.e-5,.55),(0,7,1500.,1.e-8,.08))


def budget(rule):
    assert rule in (5,6,7)
    N,MAIN,stages=(10570,6670,(-3,-5,-7))if rule==7 else(8192,5456,(2,3,rule))
    n=[3*len(fp.table(k))for k in stages]
    assert n==([21,45,81]if rule==7 else [30,57,90])
    terminal=sum((j+1)*3*len(fp.table(u))for u,j,*_ in FINAL)
    dense=9*515*2
    slots=[N*n[0],MAIN*sum((j+1)*q for q,(j,*rest)in zip(n,SCHEDULE)),
              DENSE*dense,FINALISTS*(terminal+dense)]
    assert sum(slots)==25919136,slots
    return dict(n=N,main=MAIN,dense=DENSE,polished=FINALISTS,slots=slots,total=sum(slots),
          stages=[(j,k,*p) for k,(j,_,*p)in zip(stages,SCHEDULE)],end=FINAL)


def nodes_hash(k):
    seq=(-3,-5,-7)if k==7 else(2,3,k)
    return sha256(b''.join(fp.table(q).tobytes()for q in seq)).hexdigest()


def check(tag='r3bankCheck'):
    tests=[]
    from r3_fieldoptics import normal as joint_normal
    from r3_fieldrule import get
    for k in (5,6,-3,-5,-7):
        which=7 if k<0 else k
        b=budget(which)
        Z=[];P=[];R=[]
        for row in read('runs/r3lastangle.json'):
            x,p,s=load(row['key']);assert s==10
            Z.append(x);P.append(p)
            R.append(joint_normal(x,G[p],get(-k))if k<0 else sept.normal(x,G[p],sept.rule(k)))
        A=np.stack(R)
        v=fp.flow(cp.asarray(np.stack(Z)),cp.asarray(G[np.stack(P)]),0,k,.75,.45,2.2,True).get()
        assert np.all(v[:,39]==1.)
        i,j=np.tril_indices(8);t=np.sqrt(np.diagonal(A,axis1=1,axis2=2))
        err=float(np.max(abs(v[:,:36]-A[:,i,j])/(t[:,i]*t[:,j])))
        assert err<1.e-9
        print(k,b['slots'],b['total'],err)
        tests.append(dict(k=which,grid=k,normal_error=err,cases=len(A),budget=b,digest=nodes_hash(which)))
    doc=dict(tests=tests,kernel=sha256(fp.source().encode()).hexdigest(),proposal=sha256(proposal.source().encode()).hexdigest())
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=2)+'\n')


def nested(code,seed,N):
    order,law,mode=map(int,code)
    p,a,d=proposal.generate(order,law,5,mode,seed,12)
    n=len(a['index'])
    assert d['trials']==394272 and n>=N
    first=np.sort(np.random.default_rng(seed+671).choice(n,4096,replace=False))
    more=np.setdiff1d(np.arange(n),first)
    add=np.sort(np.random.default_rng(seed+673).choice(more,4096,replace=False))
    which=np.r_[first,add]
    if N>8192:
        rest=np.setdiff1d(more,add)
        final=np.sort(np.random.default_rng(seed+677).choice(rest,N-8192,replace=False))
        which=np.r_[which,final]
    assert len(np.unique(which))==N
    return p,{k:q[which]for k,q in a.items()},d


def fit(p,a,k):
    b=budget(k)
    MAIN=b['main']
    start=time.monotonic()
    g=p[a['index']]
    states=[]
    for h in range(0,len(g),4096):
        sl=slice(h,h+4096)
        z=cp.asarray(a['value'][sl,:9].copy())
        v=fp.flow(z,cp.asarray(G[g[sl]]),0,b['stages'][0][1],.75,.45,2.2)
        states.append(v[:,9].get())
    rank=np.concatenate(states)
    first=np.argsort(rank,kind='stable')[:MAIN]
    assert len(first)==MAIN and rank[first[-1]]<1.e16
    x=cp.asarray(a['value'][first,:9]);t=cp.asarray(G[g[first]])
    t1=time.monotonic();tr=[]
    for j,q,*args in b['stages']:
        state=fp.flow(x,t,j,q,*args)
        tr.append(state[:,9].get())
    dense=np.argsort(tr[-1],kind='stable')[:DENSE]
    assert np.all(tr[-1][dense]<1.e16)
    t2=time.monotonic()
    m,c,e,good=full_gpu(cp.ascontiguousarray(x[dense]),g[first[dense]])
    cost=np.where(good,c+np.maximum(0.,e)**2*1.e4,np.inf)
    sel=np.argsort(cost,kind='stable')[:FINALISTS]
    assert np.isfinite(cost[sel]).all()
    i=g[first[dense[sel]]]
    t3=time.monotonic()
    y=cp.asarray(m[sel]);v=cp.asarray(G[i])
    for q,j,*args in FINAL:fp.flow(y,v,j,q,*args)
    z,r,h,ok=full_gpu(y,i)
    fall=good[sel]&(e[sel]<=0.)&((~ok)|(h>0.)|(r>c[sel]))
    z[fall]=m[sel][fall];h[fall]=e[sel][fall];r[fall]=c[sel][fall];ok[fall]=True
    take=ok&(h<=0.)
    order=np.argsort(np.where(take,r,np.inf),kind='stable')
    assert take[order[0]]and np.all(abs(z[:,8]-.999997)<2.e-9)
    a.update(cost=rank,stage=first,tracking=np.stack(tr),dense_index=dense,dense=m,merit=c,v=e,live=good,
        sel=sel[order],z=z[order],pair=i[order],score=r[order],viol=h[order],valid=ok[order],reverted=fall[order])
    return dict(budget=b,eligible=int(take.sum()),reverted=int(fall.sum()),best=float(r[order[0]]),
             best_glass=[names[j]for j in i[order[0]]],time=[t1-start,t2-t1,t3-t2,time.monotonic()-t3])


def run(tag='r3bank',src='r3pv',methods='65',codes='all',seed='23567'):
    chk=read('runs/r3bankCheck.json');t0=time.monotonic()
    assert chk['kernel']==sha256(fp.source().encode()).hexdigest()
    assert chk['proposal']==sha256(proposal.source().encode()).hexdigest()
    seq=[str(i)+str(j)+str(k)for i in range(2)for j in range(2)for k in range(4)]
    if codes!='all':seq=codes.split(',')
    for ix,code in enumerate(seq):
        x=Path('runs/'+src+'_'+code+'.npz');ref=read(x.with_suffix('.json'))
        assert ref['source']==chk['proposal'] and ref['file']==sha256(x.read_bytes()).hexdigest()
        for u in np.roll(list(map(int,methods)),ix%len(methods)):
            k=int(u);title=tag+str(k)+'_'+code
            f=Path('runs/'+title+'.npz')
            r=next(q for q in chk['tests']if q['k']==k)
            assert r['digest']==nodes_hash(k)
            if f.with_suffix('.json').exists():
                d=read(f.with_suffix('.json'))
                assert d['input']==ref['file']and d['file']==sha256(f.read_bytes()).hexdigest()
                assert d['rule']==k and d['nodes']==r['digest'] and d['kernel']==chk['kernel']
                print(title,'reuse');continue
            # Recompute for each arm. Charge all generation to that arm.
            p,a,d=nested(code,int(seed),budget(k)['n'])
            assert all(d[z]==ref[z]for z in ('order','law','mode','power','trials','candidates','seed','pairs','steps'))
            with np.load(x)as A:assert all(np.array_equal(a[q][:4096],A[q])for q in a)
            d.update(fit(p,a,k))
            np.savez_compressed(f,**a)
            d.update(tag=title,rule=k,source=src+'_'+code,input=ref['file'],kernel=chk['kernel'],nodes=r['digest'],
               file=sha256(f.read_bytes()).hexdigest(),device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
            assert d['device']==ref['device']
            f.with_suffix('.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
            print(title,d['best'],d['best_glass'],d['eligible'],round(sum(d['time']),3),round(time.monotonic()-t0,2))


if __name__=='__main__':
    if len(sys.argv)==1:check()
    else:run(*sys.argv[1:])

