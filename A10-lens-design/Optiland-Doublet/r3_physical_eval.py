"""Read the device archives from the locked CPU interpreter. Audit membership,
dense scores and constraint checks on a sample, then score the best actual
prescriptions with the unmodified evaluator and independent tracer.
"""
from r3_glass import *
from r3_outcome import certify
from base import measure
from hashlib import sha256


def data_file(t):
    path=Path('runs/'+t+'.npz')
    meta=read(path.with_suffix('.json'))
    assert meta['hash']==sha256(path.read_bytes()).hexdigest()
    return meta,np.load(path)


def audit(tag,start,end):
    first=read('runs/'+tag+'_%03d.json'%start)
    key=first['key'];pair=catalog();P=pair[:len(pair)//2]
    if V[load(key)[1][0]]>V[load(key)[1][1]]:P=pair[len(pair)//2:]
    assert sha256(P.tobytes()).hexdigest()==first['pairs']
    stride=first['stride']
    assert 0<=start<end<=stride
    marks=np.zeros(len(P),bool)
    known=load('r3focus')[1];base=report('r3focus')['score']
    candidates=[];stats=[];errors=[];traces=eligible=valid=close=0
    rng=np.random.default_rng(4801)
    archive={};max_abs=0.
    seconds=0.
    for j in range(start,end):
        label=tag+'_%03d'%j
        d,q=data_file(label)
        assert all(d[k]==first[k] for k in ('tag','key','stride','pairs','schedule','kernel','rule','device','weighted_rays'))
        idx=np.arange(j,len(P),stride,dtype=np.int32)
        assert np.array_equal(q['index'],idx) and np.array_equal(q['pair'],P[idx])
        assert not np.any(marks[idx])
        marks[idx]=True
        score,v,z,tracking,c=(q[k]for k in ('score','violation','z','tracking','valid'))
        assert c.sum()==d['traced'] and np.all(z[:,8]==.999997)
        good=(v<=0.)&c
        assert (score[good]<=.00430065).sum()==d['near']and good.sum()==d['feasible']
        close+=d['near'];valid+=int(c.sum());eligible+=int(good.sum())
        traces+=len(idx)*(d['weighted_rays']+d['terminal_ray_slots'])
        seconds+=sum(d['duration'])
        pos=np.flatnonzero(c)
        rank=np.argsort(score[good])
        if len(rank):
            best=np.flatnonzero(good)[rank[:50]]
            for h in best:
                k=int(idx[h])
                candidates.append((score[h],k,z[h].tolist()))
        else:best=np.array([],int)
        sample=np.unique(np.r_[best[:3],rng.choice(pos,min(12,len(pos)),replace=False)])
        for x in sample:
            r,e,a=measure(z[x],P[idx[x]],10,5,0.)
            errors.append([abs((r/20.)**2-score[x])/(1.+score[x]),abs(v[x]-e)/(1.+abs(e))])
        archive[label]=d['hash']
        q.close()
    err=np.max(errors,axis=0)
    print('independent dense',len(errors),err,'cover',int(marks.sum()),'pass',eligible,'near',close)
    assert np.all(err<[2.e-7,1.e-8])
    results=[]
    for score,k,z in sorted(candidates)[:50]:
        results.append(dict(id=k,pair=[names[t]for t in P[k]],z=z,score=float(score),
                    reference=bool(np.array_equal(P[k],known))))
    assert len(results)>0
    return dict(key=key,tag=tag,rule=first['rule'],start=start,end=end,stride=stride,
              covered=int(marks.sum()),complete=bool(marks.all()),valid=valid,feasible=eligible,near=close,
              comparisons=len(errors),relative_error=err.tolist(),schedule=first['schedule'],
              summed_batch_duration=seconds,planned_slots=traces,archive=archive,best=results)


def grade(tag,start,end,out,count=6):
    r=audit(tag,start,end);d,Q0=data_file(out)
    assert d['start']==start and d['end']==end and d['tag']==tag
    records=[];pre=r['best'][0]
    data=catalog()
    if V[load(r['key'])[1][0]]>V[load(r['key'])[1][1]]:data=data[len(data)//2:]
    original=certify(out+'pre',np.array(pre['z']),data[pre['id']],10)
    print('pre',original.get('score'),original['eligible'])
    if original['eligible']:assert abs(pre['score']-original['score'])<2.e-10
    for k,(z,i,id0)in enumerate(zip(Q0['z'][:count],Q0['i'][:count],Q0['id'][:count])):
        assert np.array_equal(i,data[id0])
        assert abs(z[8]-.999997)<1.e-9
        q=certify(out+'top'+str(k),z,i,10)
        q['id']=int(id0)
        if q['eligible']:assert abs(q['independent']-q['score'])<1.e-10
        records.append(q)
        print(q['key'],q['glass'],q.get('score'),q['eligible'])
    r.update(refinement=out,refined_hash=d['hash'],before=original,locked=records)
    Path('runs/'+out+'_audit.json').write_text(json.dumps(r,indent=2)+'\n')


if __name__=='__main__':
    a=sys.argv
    if a[1]=='audit':
        item=audit(a[2],*map(int,a[3:5]))
        Path('runs/'+a[5]+'.json').write_text(json.dumps(item,indent=2)+'\n')
    else:grade(a[1],*map(int,a[2:4]),a[4],*map(int,a[5:]))

