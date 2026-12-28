"""Audit nested proposals and compare equal-ray physical winners under locked grading."""
from r3_glass import *
from r3_outcome import certify
from base import measure
from hashlib import sha256
import r3_pivot as pv


def digest(path):return sha256(Path(path).read_bytes()).hexdigest()


def batch(label):
    f=Path('runs/'+label+'.npz')
    d=read(f.with_suffix('.json'))
    assert digest(f)==d['file']and d['tag']==label
    with np.load(f)as v:return d,{k:v[k]for k in v.files}


def one(key,original,test):
    d,a=batch(key);v,r=batch(d['source']);k=d['rule']
    assert k in (8,9)and d['identity']==test['identity']
    assert d['input']==original['file']==v['file']
    assert d['identity']['code']==digest('r3_colour_gpu.py')
    assert d['identity']['fit']==digest('r3_focusbank.py')
    assert all(d[t]==v[t]for t in ('device','order','power','law','mode','steps','histogram','seed','trials','candidates','pairs'))
    assert all(np.array_equal(a[t][:8192],r[t])for t in ('value','number','index','length','param','cost'))
    assert d['budget']==test['budgets'][k-8]
    n,m,w=(8192,5456,57) if k==8 else (8240,5568,54)
    slots=[30*n,m*(19*30+20*w+14*90),512*9270,112*(12*234+10*513+8*3120+9270)]
    b=d['budget']
    assert b['slots']==slots and sum(slots)==b['total']==25919136 and d['trials']==394272
    assert [s[:2]for s in b['stages']]==[[18,2],[19,3 if k==8 else 'C7'],[13,'C9']]
    assert b['end']==v['budget']['end']and b['n']==n and b['main']==m
    if k==8:
        assert np.array_equal(a['stage'],r['stage'])and np.array_equal(a['tracking'][:2],r['tracking'][:2])
    assert len(a['value'])==n
    seq=a['stage'];dense=a['dense_index'];sel=a['sel']
    assert np.array_equal(seq,np.argsort(a['cost'],kind='stable')[:m])
    assert np.array_equal(dense,np.argsort(a['tracking'][-1],kind='stable')[:512])
    cost=np.where(a['live'],a['merit']+np.maximum(0.,a['v'])**2*1.e4,np.inf)
    assert np.array_equal(np.sort(sel),np.sort(np.argsort(cost,kind='stable')[:112]))
    chosen=seq[dense[sel]]
    p=pv.reference()
    if d['order']:p=p[:,::-1].copy()
    assert sha256(p.tobytes()).hexdigest()==d['pairs']
    assert np.array_equal(a['pair'],p[a['index'][chosen]])
    assert np.max(abs(a['z'][:,8]-.999997))<2.e-9
    seed=d['seed'];order=d['order']
    idx=a['index'];num=a['number']
    assert len(np.unique(idx+num*len(p)))==n
    sub=np.unique(np.r_[chosen,np.arange(8192,n,dtype=int)])
    base=pv.qmc.Sobol(d=12,seed=seed+order).random_base2(5)
    shift=np.random.default_rng(17*seed+order).random((len(p),12))
    u=base[num[sub]]+shift[idx[sub]];u-=np.floor(u)
    par=pv.choice(u,order,d['law'])
    z,l,y,flag,_=pv.pivot(G[p[idx[sub]]],par,np.ascontiguousarray(u[:,8:]),d['mode'],d['steps'])
    assert np.all(flag==1)and np.max(abs(z-a['param'][sub]))<2.e-7 and np.max(abs(l-a['length'][sub]))<2.e-7
    assert np.max(abs(y-a['value'][sub])/(1.+abs(y)))<2.e-7
    good=a['valid']&(a['viol']<=0.)
    assert good[0]and good.sum()==d['eligible']and a['score'][good].min()==a['score'][0]==d['best']
    mis=[]
    for j in np.flatnonzero(a['valid']):
        rr,vio,_=measure(a['z'][j],a['pair'][j],10,5,0.)
        mis.append([abs((rr/20.)**2-a['score'][j])/(1.+a['score'][j]),abs(vio-a['viol'][j])/(1.+abs(vio))])
    assert np.max(mis)<2.e-7
    winner=certify(key+'_locked',a['z'][0],a['pair'][0],10,100.999997)
    assert winner['eligible']and abs(winner['score']-d['best'])<1.e-8
    overlap=len(np.intersect1d(seq[dense],r['stage'][r['dense_index']]))
    return dict(tag=key,rule=k,side=order,winner=winner,reference=original['winner']['score'],
             delta=float(winner['score']-original['winner']['score']),host=len(mis),overlap=overlap,
             new_root_count=int((chosen>=8192).sum()),replayed=len(sub),file=d['file'],input=v['file'],slots=slots)


def run(tag='r3colour',codes='all'):
    test=read('runs/r3colourCheck.json')
    rec=[r for r in read('runs/r3bank_audit.json')['rows'] if r['rule']==5]
    rows=[]
    for t in rec:
        code=t['tag'].split('_')[-1]
        if codes!='all'and code not in codes.split(','):continue
        for k in (8,9):
            d=one(tag+str(k)+'_'+code,t,test)
            rows.append(d)
            print(d['tag'],d['winner']['score'],d['delta'],d['overlap'])
    totals=[]
    for side in (0,1):
        for k in (8,9):
            group=[v for v in rows if v['rule']==k and v['side']==side]
            if not group:continue
            x=np.array([v['winner']['score']for v in group])
            y=np.array([v['delta']for v in group])
            totals.append(dict(side=side,rule=k,count=len(x),mean=float(x.mean()),best=float(x.min()),
                threshold=int((x<.00430065).sum()),better=int((y<-1.e-9).sum()),worse=int((y>1.e-9).sum()),
                mean_shared_dense=float(np.mean([v['overlap']for v in group]))))
            print(totals[-1])
    out=dict(rows=rows,totals=totals,replayed=sum(r['replayed']for r in rows),host=sum(r['host']for r in rows),
        error=max(abs(r['winner']['delta'])for r in rows))
    path=Path('runs/'+tag+('_audit' if codes=='all' else '_pilot')+'.json')
    path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

