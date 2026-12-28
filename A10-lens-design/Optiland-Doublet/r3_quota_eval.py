"""Independent audit of the half and quarter budgets, all ranking stages and return scores."""
from r3_glass import *
from base import grid,measure
from r3_outcome import certify
from hashlib import sha256
import r3_pivot as pv


def check(key):
    p=Path('runs/'+key+'.npz')
    doc=read(p.with_suffix('.json'))
    assert doc['tag']==key and doc['file']==sha256(p.read_bytes()).hexdigest()
    return doc,p


def replay(label):
    d,f=check(label)
    ref,source=check(d['ref'])
    spec=read('runs/r3quotaCheck.json')
    assert d['identity']==spec['identity']
    assert d['identity']['algorithm']==sha256(Path('r3_quota_gpu.py').read_bytes()).hexdigest()
    assert ref['device']==d['device'] and ref['file']==d['input']
    assert all(d[k]==ref[k]for k in ('mode','order','law','trials','seed','steps','histogram','pairs','candidates'))
    assert d['trials']==394272 and d['power']==5
    with np.load(f)as v:a={k:v[k]for k in v.files}
    opts=d['setting'];scale=int(opts[0]);baseline=opts[1]=='b'
    assert scale in (2,4)and opts[1]in 'bn'
    if baseline:
        n=4096//scale;dense=512//scale;pilots=32//scale
        ix=np.sort(np.random.default_rng(d['seed']+679).permutation(4096)[:n])
        assert np.array_equal(a['stage'],np.argsort(a['cost'],kind='stable')[:dense])
        ranking=a['stage']
        assert d['first']==dense and [u[:2]for u in d['stages']]==[[18,[3,3]],[19,[5,4]],[13,[5,4]]]
        assert d['polish']==[[2,4.,10],[3,20.,10],[4,500.,8],[5,4000.,6]]
        end=9*(sum(11*it*len(grid(q)[0])for q,_,it in d['polish'])+515)
        parts=[n*81,dense*(19*81+34*180),dense*9270,pilots*end]
        current=(a['r']/20.)**2;valid=np.isfinite(current+a['viol'])
    else:
        n,m,b,dense,pilots=([10563,3951,1733,224,48]if scale==2 else [9767,1930,597,80,16])
        assert d['limits']==[n,m,b,dense,pilots]
        ix=np.arange(n);ranking=ix
        for j,r in enumerate((m,b,dense)):
            assert len(a['loss'+str(j)])==len(ranking)
            ranking=ranking[np.argsort(a['loss'+str(j)],kind='stable')[:r]]
            assert np.array_equal(ranking,a['kept'+str(j)])
        parts=[19*n*12,20*m*54,14*b*90,dense*9270,pilots*(12*234+10*513+8*3120+9270)]
        current=a['score'];valid=a['valid']
    assert parts==d['parts']==spec['quotas'][opts]and sum(parts)*scale==25919136
    assert len(a['value'])==n and len(a['dense'])==dense and len(a['sel'])==pilots
    with np.load(source)as old:
        for k in ('index','number','value','param','length'):assert np.array_equal(a[k],old[k][ix])
    order=d['order']
    P=pv.reference()
    if order:P=P[:,::-1].copy()
    assert d['pairs']==sha256(P.tobytes()).hexdigest()
    merit=np.where(a['live'],a['merit']+np.maximum(0.,a['v'])**2*1.e4,np.inf)
    assert np.array_equal(np.sort(a['sel']),np.sort(np.argsort(merit,kind='stable')[:pilots]))
    chosen=ranking[a['sel']];idx=a['index'][chosen]
    assert np.array_equal(P[idx],a['pair'])
    seed=d['seed']
    base=pv.qmc.Sobol(d=12,seed=seed+order).random_base2(5)
    shift=np.random.default_rng(17*seed+order).random((len(P),12))
    y=base[a['number'][chosen]]+shift[idx];y-=np.floor(y)
    x,l,v,flag,_=pv.pivot(G[P[idx]],pv.choice(y,order,d['law']),np.ascontiguousarray(y[:,8:]),d['mode'],d['steps'])
    assert np.all(flag==1)and np.max(abs(x-a['param'][chosen]))<2.e-7
    assert np.max(abs(l-a['length'][chosen]))<2.e-7 and np.max(abs(v-a['value'][chosen])/(1.+abs(v)))<2.e-7
    assert np.max(abs(a['z'][:,8]-.999997))<2.e-9
    good=valid&(a['viol']<=0.)
    assert good[0]and good.sum()==d['eligible'] and current[0]==current[good].min()
    assert abs(current[0]-d['best'])<1.e-12
    mis=[]
    for k in np.flatnonzero(valid):
        rr,h,_=measure(a['z'][k],a['pair'][k],10,5,0.)
        mis.append([abs((rr/20.)**2-current[k])/(1.+current[k]),abs(h-a['viol'][k])/(1.+abs(h))])
    assert np.max(mis)<2.e-6
    winner=certify(label+'_locked',a['z'][0],a['pair'][0],10,100.999997)
    assert winner['eligible']and abs(winner['score']-d['best'])<1.e-8
    return dict(code=label.split('_')[-1],setting=opts,arm=opts[1],factor=scale,side=order,winner=winner,
        input=ref['file'],digest=d['file'],parts=parts,slots=sum(parts),host=len(mis),roots=pilots,
        seed=d['seed'],seconds=d['seconds'],cpu=np.max(mis,axis=0).tolist())


def run(label='r3quota',codes='all'):
    base=read('runs/r3pv_audit.json')
    table=[];totals=[]
    for row in base:
        code=row['tag'].split('_')[-1]
        if codes!='all'and code not in codes.split(','):continue
        for factor in (2,4):
            for arm in 'bn':
                r=replay(label+str(factor)+arm+'_'+code)
                r.update(full_baseline=row['winner']['score'])
                table.append(r)
                print(code,r['setting'],r['winner']['score'])
    for side in (0,1):
        for factor in (2,4):
            group=[r for r in table if r['side']==side and r['factor']==factor]
            if not group:continue
            x,y=[np.array([r['winner']['score']for r in group if r['arm']==a])for a in 'bn']
            totals.append(dict(side=side,factor=factor,count=len(x),budget=25919136//factor,
                baseline=float(x.mean()),new=float(y.mean()),change=float(1-y.mean()/x.mean()),
                best=[float(x.min()),float(y.min())],hit=[int((v<.00430065).sum())for v in (x,y)],
                wins=int((y<x-1.e-9).sum()),loss=int((y>x+1.e-9).sum()),tie=int((abs(y-x)<=1.e-9).sum())))
            print(totals[-1])
    data=dict(rows=table,summary=totals,host=sum(r['host']for r in table),roots=sum(r['roots']for r in table),
       max_error=max(abs(r['winner']['delta'])for r in table))
    path=Path('runs/'+label+('_audit' if codes=='all' else '_pilot')+'.json')
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

