"""Audit paired root proposals, pupils, re-ranking, dense optics and cost."""
from r3_glass import *
from r3_outcome import certify
import r3_pivot as pv
from base import measure,grid
from hashlib import sha256


def inspect(key,reference):
    path=Path('runs/'+key+'.npz')
    d=read(path.with_suffix('.json'))
    ref=read('runs/'+d['source']+'.json')
    assert sha256(path.read_bytes()).hexdigest()==d['file']
    assert d['input']==ref['file']==reference['file']and d['device']==reference['device']
    assert ref['source']==read('runs/r3bankCheck.json')['proposal']
    assert all(ref[k]==d[k]for k in ('power','mode','order','law','seed','steps','trials','pairs','candidates','histogram'))
    k=d['rule'];assert k in (5,6,7)
    test=read('runs/r3bankCheck.json')
    assert test['kernel']==d['kernel']
    for rec in [q for q in test['tests']if q['k']==k]:
        assert rec['digest']==d['nodes']and rec['budget']==d['budget']
    total,main=(10570,6670)if k==7 else(8192,5456)
    with np.load(path)as inp:a={k:inp[k]for k in inp.files}
    with np.load('runs/'+d['source']+'.npz')as v:
        for j in ('value','param','number','index','length'):
            assert np.array_equal(a[j][:4096],v[j])
    b=d['budget'];p=pv.reference()
    if d['order']:p=p[:,::-1].copy()
    assert d['pairs']==sha256(p.tobytes()).hexdigest()
    assert d['trials']==len(p)*(1<<d['power'])==394272
    assert d['histogram'][-1]==d['candidates'] and d['candidates']>=b['n']==total
    n=d['candidates'];seed=d['seed']
    f=np.sort(np.random.default_rng(seed+671).choice(n,4096,replace=False))
    more=np.setdiff1d(np.arange(n),f)
    g=np.sort(np.random.default_rng(seed+673).choice(more,4096,replace=False))
    sample=np.r_[f,g]
    if total>8192:
        tail=np.sort(np.random.default_rng(seed+677).choice(np.setdiff1d(more,g),total-8192,replace=False))
        sample=np.r_[sample,tail]
    idx=a['index'];number=a['number'];ids=number*len(p)+idx
    assert np.all((idx>=0)&(idx<len(p)))and len(np.unique(ids))==len(idx)==total
    assert np.all((number>=0)&(number<32))and np.all(np.diff(ids[np.argsort(sample)])>0)
    ph=a['stage'];dense=a['dense_index'];sel=a['sel']
    assert len(ph)==b['main']==main and len(dense)==b['dense']==512 and len(sel)==b['polished']==112
    assert np.array_equal(ph,np.argsort(a['cost'],kind='stable')[:len(ph)])
    assert a['tracking'].shape==(3,len(ph))
    assert np.array_equal(dense,np.argsort(a['tracking'][-1],kind='stable')[:len(dense)])
    merit=np.where(a['live'],a['merit']+np.maximum(0.,a['v'])**2*1.e4,np.inf)
    assert np.array_equal(np.sort(sel),np.sort(np.argsort(merit,kind='stable')[:len(sel)]))
    chosen=ph[dense[sel]]
    assert np.array_equal(p[idx[chosen]],a['pair'])and np.max(abs(a['z'][:,8]-.999997))<2.e-9
    assert [u[:2]for u in b['stages']]==([[18,-3],[19,-5],[13,-7]] if k==7 else [[18,2],[19,3],[13,k]])
    assert [u[:2]for u in b['end']]==[[[6,6],11],[[9,9],9],[0,7]]
    v,w,l=(21,45,81) if k==7 else (30,57,90)
    slots=[total*v,main*(19*v+20*w+14*l),512*9270,112*(12*234+10*513+8*3120+9270)]
    assert slots==b['slots']and sum(slots)==b['total']==25919136
    base=reference['root_screen_slots']+reference['iterative_slots']+reference['refocus_slots']
    assert base+32*9*(sum(11*j*len(grid(l)[0])for l,_,j in reference['polish'])+515)==b['total']
    # Replay the finalists and a sample of the extra half of each pool
    # directly in the host finite-angle solver, with no score feedback.
    subset=np.unique(np.r_[chosen,np.arange(4096,total,37)])
    base=pv.qmc.Sobol(d=12,seed=seed+d['order']).random_base2(5)
    shift=np.random.default_rng(17*seed+d['order']).random((len(p),12))
    u=base[number[subset]]+shift[idx[subset]];u-=np.floor(u)
    par=pv.choice(u,d['order'],d['law']);s=np.ascontiguousarray(u[:,8:])
    z,L,y,flag,_=pv.pivot(G[p[idx[subset]]],par,s,d['mode'],d['steps'])
    assert np.all(flag==1)and np.max(abs(z-a['param'][subset]))<2.e-7
    err=float(np.max(abs(y-a['value'][subset])/(1.+abs(y))))
    assert err<2.e-7 and np.max(abs(L-a['length'][subset]))<2.e-7
    good=a['valid']&(a['viol']<=0.)
    assert good[0]and good.sum()==d['eligible']and a['score'][good].min()==a['score'][0]==d['best']
    mis=[]
    for j in np.flatnonzero(a['valid']):
        rr,v,_=measure(a['z'][j],a['pair'][j],10,5,0.)
        mis.append([abs((rr/20.)**2-a['score'][j])/(1.+a['score'][j]),abs(v-a['viol'][j])/(1.+abs(v))])
    diff=np.max(mis,axis=0);assert np.max(diff)<2.e-7
    w=certify(key+'_locked',a['z'][0],a['pair'][0],10)
    assert w['eligible'] and abs(w['score']-d['best'])<1.e-8
    return dict(tag=key,rule=k,side=d['order'],reference=reference['winner']['score'],winner=w,
        score_delta=w['score']-reference['winner']['score'],gpu_error=diff.tolist(),root_error=err,
        replays=len(subset),host=len(mis),eligible=int(good.sum()),from_extra=bool(chosen[0]>=4096),
        extra_count=int((chosen>=4096).sum()),reference_file=ref['file'],file=d['file'],slots=sum(slots),
        search_s=d['time'],proposal_s=d['generate_s'],reference_s=reference['seconds'])


def run(tag='r3bank',source='r3pv',rules='65',codes='all'):
    base=read('runs/'+source+'_audit.json')
    rows=[];results=[]
    for k in rules:
        for x in base:
            code=x['tag'].split('_')[-1]
            if codes!='all' and code not in codes.split(','):continue
            name=tag+k+'_'+code
            q=inspect(name,x)
            rows.append(q)
            print(name,q['winner']['score'],q['score_delta'],q['from_extra'],q['host'])
        for side in (0,1):
            cells=[q for q in rows if q['side']==side and q['rule']==int(k)]
            if not cells:continue
            u=np.array([v['reference']for v in cells]);v=np.array([r['winner']['score']for r in cells])
            y=v-u
            results.append(dict(k=int(k),side=side,cells=len(cells),best=float(v.min()),baseline=float(u.mean()),
                mean=float(v.mean()),mean_frac_change=float(np.mean(y/u)),median_frac_change=float(np.median(y/u)),
                improved=int((y<-1.e-9).sum()),unchanged=int((abs(y)<=1.e-9).sum()),worse=int((y>1.e-9).sum()),
                reference_seconds=sum(sum(r['reference_s'])for r in cells),
                seconds=sum(sum(r['search_s'])+r['proposal_s']for r in cells)))
            print(results[-1])
    doc=dict(rows=rows,results=results,host=sum(u['host']for u in rows),root=sum(u['replays']for u in rows),
        max_error=max(abs(q['winner']['delta'])for q in rows))
    Path('runs/'+tag+'_audit.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

