"""Replay the sealed start pairs and measure the timed, hardware-matched trials."""
from r3_race import read,digest,make,fingerprint
from r3_mp_eval import summary
from r3_bank_eval import inspect
import json,sys,statistics
from pathlib import Path


def grade(tag='r3race',start='0',end='32'):
    plan=read('runs/'+tag+'_plan.json')
    assert plan==dict(make(),fingerprint=fingerprint())
    for t in plan['trials'][int(start):int(end)]:
        k=t['tag'];file=Path('runs/'+tag+'_graded_'+k+'.json')
        d=read('runs/'+tag+'_'+k+'.json')
        assert d['trial']==t
        for x,h in d['digests'].items():assert digest('runs/'+x)==h
        if file.exists():
            old=read(file)
            assert old['digests']==d['digests']and old['trial']==t
            print(k,'reuse')
            continue
        record={}
        for u in '057':
            key=tag+u+'_'+k
            a=read('runs/'+key+'.json')
            assert a['seconds']==d['seconds'][u]and a['best']==d['winners'][u]
            assert [a['order'],a['law'],a['mode']]==list(map(int,k[-3:]))
            assert a['seed']==t['seed']and a['trials']==plan['roots']
            if u=='0':row=summary(key)
            else:
                row=inspect(key,record['0'])
                assert row['slots']==plan['slots']
            assert row['winner']['eligible']and abs(row['winner']['score']-a['best'])<1.e-8
            record[u]=row
        d['records']=record
        file.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
        print(k,*[round(record[u]['winner']['score'],12)for u in '057'])


def aggregate(tag='r3race'):
    plan=read('runs/'+tag+'_plan.json')
    assert plan==dict(make(),fingerprint=fingerprint())
    items=[]
    hosts,roots,total=0,0,0
    devices=set();greatest=0.
    for t in plan['trials']:
        k=t['tag'];f='runs/'+tag+'_graded_'+k+'.json'
        d=read(f)
        assert d['trial']==t
        assert d['digests']==read('runs/'+tag+'_'+k+'.json')['digests']
        b=d['records']['0']
        results={}
        for u in '057':
            r=d['records'][u];w=r['winner']
            assert w['eligible']and not w['violations']
            if u=='0':
                hosts+=r['cpu_compared'];roots+=r['audited_roots'];devices.add(r['device'])
            else:hosts+=r['host'];roots+=r['replays']
            greatest=max(greatest,abs(w['delta']))
            results[u]=dict(score=w['score'],seconds=d['seconds'][u],glass=w['glass'],
                timely=d['seconds'][u]<=plan['limit'],hit=w['score']<=plan['hit'],
                lens=w['key'],delta=w['score']-b['winner']['score'])
            total+=1
        items.append(dict(pair=t,side=int(k[1]),results=results,check=digest(f)))
    assert len(devices)==1 and total==96
    out=dict(arms='057',n=total,host=hosts,roots=roots,max_error=greatest,device=next(iter(devices)),
       plan=digest('runs/'+tag+'_plan.json'),pairs=items,summary=[])
    for side in (0,1):
        v=[i['results']for i in items if i['side']==side]
        assert len(v)==16
        for u in '057':
            a=[t[u]for t in v]
            y=[t['score']for t in a]
            T=[t['seconds']for t in a]
            r=dict(arm=u,side=side,n=len(y),mean=statistics.mean(y),best=min(y),worst=max(y),
               hits=sum(t['hit']for t in a),timely=sum(t['timely']for t in a),
               hits_within=sum(t['hit']and t['timely']for t in a),
               mean_paired_fraction=statistics.mean(t[u]['delta']/t['0']['score']for t in v),
               median_s=statistics.median(T),max_s=max(T),improved=sum(t['delta']<-plan['delta']for t in a),
               tie=sum(abs(t['delta'])<=plan['delta']for t in a),worse=sum(t['delta']>plan['delta']for t in a),
               no_more_time=sum(t[u]['seconds']<=t['0']['seconds']for t in v),
               hit_when_faster=sum(t[u]['seconds']<=t['0']['seconds']and t[u]['hit']for t in v))
            out['summary'].append(r)
            print(r)
    Path('runs/'+tag+'_review.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if sys.argv[1:2]==['report']:aggregate(*sys.argv[2:])
    else:grade(*sys.argv[1:])

