"""Paired prospective test separating coverage, continuation and ray allocation.

All methods share the number of optical slots and attempted projections.
Only the lower-Abbe-front orientation is tested. The frozen primary
comparison is read only for its kernel signatures and non-overlapping seeds.
"""
import random,itertools,sys,time,json
from hashlib import sha256
from pathlib import Path
import numpy as np
import r3_neighbor as method

def path(key):return Path('runs/'+key+'.json')
def h(p):return method.filehash(p)
def get(key):return method.readfile(path(key))
def put(key,data):path(key).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def arm(m):return m//2+1
def sources():return dict(method.fingerprint(),**{'r3_balance.py':h(__file__)})
def plan(label):
    p=get(label+'_plan')
    assert sources()==p['sources']
    return p

def freeze(label):
    earlier=get('r3n8_plan')
    assert method.fingerprint()==earlier['sources']
    new=random.Random(73260457)
    codes=[str(i)+'0'+str(j)+str(k)for i,j,k in itertools.product(range(3),range(2),range(4))]
    new.shuffle(codes)
    seeds=new.sample(range(332217,2000000000),len(codes))
    assert not set(seeds)&{t['seed']for t in earlier['rows']}
    jobs=[]
    for i,(key,s)in enumerate(zip(codes,seeds)):
        if i%6==0:
            base=''.join(new.sample('012345',6))
            perms=[base[z:]+base[:z]for z in range(6)]
            new.shuffle(perms)
        jobs.append(dict(key=key,seed=s,order=perms[i%6]))
    variants=[]
    for m in range(6):
        v=arm(m)
        variants.append(dict(method=m,donation=m>=2,by_glass=m%2==1,sizes=list(method.SIZES[v]),slots=method.slots(v)))
    p=dict(rows=jobs,variants=variants,full=6479784,roots=98568,max_steps=12,
       threshold=.00430065,tie=1.e-9,side=0,f=100.999997,sources=sources(),main_plan=h(path('r3n8_plan')),
       contrasts=[[0,1],[2,3],[4,5],[0,2],[1,3],[2,4],[3,5]],
       protocol='Each algorithm reprojects and pays its own budget. Comparison by locked hit and score. '
       'Time exploratory only. If a pool is too small, flag incomplete and make no equal-work claim. '
       'Same 2 x 4 settings, 3 new shifts per setting. No evaluation of opposite orientation.')
    key=label+'_plan'
    if path(key).exists():assert get(key)==p
    else:put(key,p)
    print(label,h(path(key)),len(jobs))

def choose(ix,n,strat,seed):
    draw=np.random.default_rng(seed+671).permutation(len(ix))
    assert len(draw)>=n
    if strat:
        p=np.argsort(ix[draw],kind='stable')
        changes=np.r_[True,np.diff(ix[draw[p]])!=0]
        k=np.arange(len(p))
        depth=np.empty_like(p)
        depth[p]=k-np.maximum.accumulate(k*changes)
        draw=draw[np.argsort(depth,kind='stable')]
    return np.sort(draw[:n])

def device_trial(g,m,code,seed):
    cp=g.cp
    cp.cuda.Stream.null.synchronize()
    t=time.perf_counter()
    cat,a,d=g.propose(code,seed,m>=2)
    v=arm(m);n=method.SIZES[v][0]
    ix=choose(a['index'],n,bool(m%2),seed)
    b={k:a[k][ix] for k in method.KEYS}
    projected=time.perf_counter()-t
    d.update(g.funnel(cat,b,v))
    cp.cuda.Stream.null.synchronize()
    seconds=time.perf_counter()-t
    d.update(seconds=seconds,projection_s=projected,variant=m,code=code,parts=method.slots(v),
             unique=len(np.unique(b['index'])),device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    assert d['trials']==98568 and sum(d['parts'])==6479784
    if (m in (0,2,5)):assert np.array_equal(ix,method.select(a,v,seed))
    return b,d

def refs(label,row):
    key=label+'_'+row['key']
    a=get(key)
    assert a['trial']==row and len(a['files'])==12
    for s,q in a['files'].items():assert h(Path('runs')/s)==q
    return a

def work(label,first='0',end='24'):
    import r3_neighbor_gpu as g
    p=plan(label)
    assert get('r3quotaCheck')['identity']==g.quota.identity()
    for m in (0,2,5):device_trial(g,m,'000',method.SEED)
    print('warm')
    for row in p['rows'][int(first):int(end)]:
        code=row['key'];prefix=label+'_'+code
        if path(prefix).exists():
            refs(label,row);print('reuse',code);continue
        pool={};files={}
        for a in row['order']:
            m=int(a)
            b,d=device_trial(g,m,code[-3:],row['seed'])
            k=label+a+'_'+code;z=path(k).with_suffix('.npz')
            np.savez_compressed(z,**b)
            d.update(file=h(z),plan=h(path(label+'_plan')))
            put(k,d);files[z.name]=d['file'];files[path(k).name]=h(path(k))
            assert d['pool']==pool.setdefault(m>=2,d['pool'])
            print(code,m,d['candidates'],d['unique'],d['best'],round(d['seconds'],3))
        put(prefix,dict(trial=row,files=files))

def review(label,row,m,pool,cat):
    from r3_outcome import certify
    from base import measure
    code=row['key'];key=label+str(m)+'_'+code
    d=get(key);v=arm(m);n,u,b,t,c=method.SIZES[v]
    assert d['plan']==h(path(label+'_plan'))and d['variant']==m and d['code']==code[-3:]
    assert d['file']==h(path(key).with_suffix('.npz')) and d['limits']==[n,u,b,t,c]
    stats,a=pool
    for k,x in dict(stats,**method.history(*map(int,code[-3:]),row['seed'])).items():assert d[k]==x
    assert d['pairs']==method.checkbytes(cat)and d['trials']==98568
    assert d['parts']==[228*n,1080*u,1260*b,9270*t,42168*c]and sum(d['parts'])==6479784
    with np.load(path(key).with_suffix('.npz'))as f:z={k:f[k]for k in f.files}
    # Independent round-robin ordering using counters, without sorting spectra.
    order=np.random.default_rng(row['seed']+671).permutation(len(a['index']))
    if m%2:
        count=np.zeros(len(cat),int);levels=[]
        for j in order:
            i=a['index'][j];levels.append(count[i]);count[i]+=1
        order=order[np.argsort(levels,kind='stable')]
        assert d['unique']==min(n,d['breadth'])
    ix=np.sort(order[:n])
    for k in method.KEYS:assert np.array_equal(z[k],a[k][ix]),(key,k)
    assert len(np.unique(z['index']))==d['unique']
    j=np.arange(n)
    for w,target in enumerate((u,b,t)):
        raw=z['loss'+str(w)]
        assert len(raw)==len(j)
        j=j[np.argsort(raw,kind='stable')[:target]]
        assert np.array_equal(j,z['kept'+str(w)])
    merit=np.where(z['live'],z['merit']+np.maximum(0.,z['v'])**2*1.e4,np.inf)
    assert len(merit)==t and np.array_equal(np.sort(z['sel']),np.sort(np.argsort(merit,kind='stable')[:c]))
    assert np.array_equal(cat[z['index'][j[z['sel']]]],z['pair'])
    assert np.max(abs(z['z'][:,8]-.999997))<2.e-9
    eligible=z['valid']&(z['viol']<=0)
    assert eligible.sum()==d['eligible'] and eligible[0]and z['score'][0]==z['score'][eligible].min()==d['best']
    errors=[]
    for i in np.flatnonzero(z['valid']):
        loss,vio,_=measure(z['z'][i],z['pair'][i],10,5,0.)
        errors.append(max(abs((loss/20.)**2-z['score'][i])/(1.+z['score'][i]),abs(vio-z['viol'][i])/(1.+abs(vio))))
    assert max(errors)<2.e-6
    result=certify(key+'_locked',z['z'][0],z['pair'][0],10,100.999997)
    assert result['eligible']and abs(result['score']-d['best'])<1.e-8
    return dict(m=m,device=d['device'],unique=d['unique'],breadth=d['breadth'],selected=n,positions=6479784,
       projected=98568,checked=len(errors),max_error=max(errors),winner=result,seconds=d['seconds'])

def audit(label,first='0',end='24'):
    import r3_neighbor_eval as ev
    p=plan(label)
    for row in p['rows'][int(first):int(end)]:
        base=refs(label,row)
        stem=label+'_audit_'+row['key']
        if path(stem).exists():
            assert get(stem)['base']==base
            continue
        cat,sets=ev.path(row['key'][-3:],row['seed'])
        items=[review(label,row,m,sets[int(m>=2)],cat)for m in range(6)]
        put(stem,dict(base=base,items=items))
        print(row['key'],[a['winner']['score']for a in items])

def report(label):
    p=plan(label);trial=[];checks={}
    for row in p['rows']:
        key=label+'_audit_'+row['key']
        d=get(key);checks[key]=h(path(key))
        assert d['base']==refs(label,row)and [u['m']for u in d['items']]==list(range(6))
        trial.append(d['items'])
    rows=[z for v in trial for z in v]
    devices={z['device']for z in rows}
    assert len(devices)==1 and len(rows)==144
    desc=dict(plan=h(path(label+'_plan')),audit=checks,device=devices.pop(),winners=len(rows),
      positions=sum(z['selected']for z in rows),checked=sum(z['checked']for z in rows),
      max_error=max(z['max_error']for z in rows),max_delta=max(abs(z['winner']['delta'])for z in rows))
    scores=np.array([[z['winner']['score']for z in v]for v in trial]);hit=scores<p['threshold']
    stats=[]
    for i in range(6):
        values=scores[:,i];batch=[v[i]for v in trial]
        item=dict(method=i,hits=int(hit[:,i].sum()),mean=float(values.mean()),best=float(values.min()),
                   worst=float(values.max()),median_s=float(np.median([z['seconds']for z in batch])),
                   unique=float(np.mean([z['unique']for z in batch])),
                   covered=sum(z['unique']==z['breadth']for z in batch))
        print('method',i,item['hits'],round(item['mean'],12),round(item['unique'],2),item['covered'])
        stats.append(item)
    contrasts=[]
    for i,j in p['contrasts']:
        diff=scores[:,j]-scores[:,i]
        contrasts.append(dict(before=i,after=j,better=int((diff<-p['tie']).sum()),worse=int((diff>p['tie']).sum()),
            new_hits=int((~hit[:,i]&hit[:,j]).sum()),lost_hits=int((hit[:,i]&~hit[:,j]).sum()),
            mean_drop=float(1-scores[:,j].mean()/scores[:,i].mean())))
    desc.update(stats=stats,comparisons=contrasts)
    put(label+'_report',desc)

if __name__=='__main__':
    dict(freeze=freeze,work=work,audit=audit,report=report)[sys.argv[1]](*sys.argv[2:])
