"""Independent membership, cost and locked-score audit of the glass search."""
from r3_hull_replay import *
from r3_outcome import certify
from r3_physical_eval import data_file


def order(key):
    i=load(key)[1]
    return int(V[i[0]]>V[i[1]])


def budget(b,s):
    q=(b['stage1']+b['stage2'],b['finalists'],b['finalists'])
    n=sum((h+1)*u*v*9*r for (h,(u,v),*a),r in zip(s,q))
    assert len(s)==3 and b['gradient_slots']==n
    assert b['terminal_slots']==2*9*(512+3)*b['finalists']
    return n+b['terminal_slots']


def audit(tag,*keys):
    labels=['joint','spread','sample','pairs']
    rank=catalog()
    trials=[];unit=None;single=None
    idx=load('r3focus')[1]
    ref=report('r3focus')['score']
    for j,key in enumerate(keys):
        P=rank.reshape(2,-1,2)[order(key)]
        R=np.flatnonzero((P==idx[None,:]).all(1))
        values=np.full(len(P),np.nan);overlap=0;maxerr=0.
        group=[]
        for arm in labels:
            label=tag+'_'+str(j)+'_'+arm
            d=read('runs/'+label+'.json')
            f=Path('runs/'+label+'.npz')
            assert hashlib.sha256(f.read_bytes()).hexdigest()==d['file']
            a=np.load(f);seed=d['seed'];config=(d['device'],d['kernel'],d['budget'],d['schedule'])
            if unit is None:unit=config
            assert unit==config
            assert d['arm']==arm and d['tag']==label and d['key']==key and d['order']==order(key)
            assert d['pair_hash']==hashlib.sha256(P.tobytes()).hexdigest() and seed==414925+j
            n=budget(d['budget'],d['schedule'])
            if single==None:single=n
            assert n==single
            m=np.arange(len(unique),dtype=np.int32)
            k,b,_=propose(m,'joint' if arm=='pairs' else arm,seed)
            assert len(b)==d['budget']['stage1'] and np.array_equal(k,a['initial'])
            cnt=4*(len(m)-len(k))
            assert cnt==d['budget']['stage2']
            y=a['stage1']
            if arm=='pairs':
                q=np.random.default_rng(seed).choice(len(P),len(b)+cnt,replace=False)
            else:
                h,centres=stars(m,k,b,y[:len(b)],P,4)
                assert np.array_equal(centres,a['centres'])
                q=np.r_[b,h]
            assert len(np.unique(q))==len(q) and np.array_equal(a['candidate'],q)
            assert np.array_equal(q[np.lexsort((q,y))[:512]],a['keep'])
            hit=np.isfinite(values[q])
            if np.any(hit):
                diff=np.abs(values[q[hit]]-y[hit])/(1.+np.abs(y[hit]))
                maxerr=max(maxerr,float(diff.max()));overlap+=int(hit.sum())
            values[q]=y
            live=a['valid'];cost=np.where(live,a['score']+np.maximum(a['violation'],0.)**2*1.e4,np.inf)
            picked=a['keep'][np.lexsort((a['keep'],cost))[:32]]
            assert np.array_equal(np.sort(a['chosen']),np.sort(picked)) and np.array_equal(a['pair'],P[a['chosen']])
            assert abs(d['best']-(a['rms'][0]/20.)**2)<1.e-16
            assert a['final_v'][0]<=0. and np.max(abs(a['z'][:,8]-.999997))<2.e-10
            z=a['z'][0];i=a['pair'][0]
            final=certify(label+'_one',z,i,10)
            assert final['eligible'] and abs(final['score']-d['best'])<2.e-10
            assert abs(final['delta'])<1.e-10 and d['best_glass']==final['glass']
            group.append(dict(arm=arm,seed=seed,first=bool(np.isin(R,q[:len(b)]).any()),
                  proposed=bool(np.isin(R,q).any()),selected=bool(np.isin(R,a['keep']).any()),
                  file=d['file'],proposal=d['proposal'],search=d['search'],elapsed=d['elapsed'],
                  best_id=int(a['chosen'][0]),eligible=d['successful'],final=final))
            print(key,arm,final['score'],final['glass'],round(d['elapsed'],3))
            a.close()
        assert overlap>0 and maxerr<1.e-10
        trials.append(dict(source=key,order=order(key),reference=report(key)['score'],
            cross_arm_repeats=overlap,relative_disagreement=maxerr,results=group))
    overview={}
    for k,label in enumerate(labels):
        sub=[t['results'][k]for t in trials]
        o=[t for t in trials if not t['order'] and t['source']!='r3focus']
        hits=sum(t['results'][k]['final']['score']<.00430065 for t in o)
        wins=sum(t['results'][k]['final']['score']<=min(y['final']['score']for y in t['results'])+1.e-10 for t in trials)
        overview[label]=dict(beat_old=hits,noncalibration_negative_first=len(o),wins_within_1e10=wins,
            best=min(i['final']['score']for i in sub),duration_median=float(np.median([i['elapsed']for i in sub])),
            median_proposal=float(np.median([sum(i['proposal'])for i in sub])))
        print(label,overview[label])
    out=dict(tag=tag,common=unit,reference=ref,pre_polish_slots=single,keys=keys,overview=overview,trials=trials,
            max_error=max(abs(r['final']['delta'])for q in trials for r in q['results']))
    Path('runs/'+tag+'_audit.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':audit(*sys.argv[1:])

