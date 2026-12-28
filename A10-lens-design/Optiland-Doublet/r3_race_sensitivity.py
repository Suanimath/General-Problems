"""Describe the impact of hardware interruptions on the sealed comparison.
A time-limited result may fail to return. Do not impute its quality.
"""
from r3_race import make,fingerprint,read,digest
from pathlib import Path
import csv,json,math,sys,statistics


def evidence(label='r3race'):
    plan=read('runs/'+label+'_plan.json')
    assert plan==dict(make(),fingerprint=fingerprint())
    order=[t['tag']for t in plan['trials']]
    logs=sorted(Path('runs').glob(label+'Run*.log'),key=lambda p:(len(p.name),p.name))
    seen=[];events=[];blocks=[]
    for f in logs:
        lines=f.read_text().splitlines()
        if not lines:continue
        data=f.with_suffix('.csv')
        steps=list(csv.DictReader(data.open()))
        completed=[];warm=[]
        for line in lines:
            v=line.split()
            if v and v[0]=='warmup':warm.append(v[1:])
            if v and v[0]in order:
                assert v[0]==order[len(seen)]and v[1]==plan['trials'][len(seen)]['order']
                for u,r in zip('057',v[2:5]):
                    assert abs(read('runs/'+label+'_'+v[0]+'.json')['seconds'][u]-float(r))<=.000501
                seen.append(v[0]);completed.append(line)
        aborted=lines[-1]=='resource or time guard'
        # If the application was killed during compilation or warm-up,
        # this deliberately charges the next block as a miss as well.
        pending=order[len(seen)] if aborted and len(seen)<len(order)else None
        if pending is not None:events.append(pending)
        blocks.append(dict(log=f.name,log_digest=digest(f),trace=data.name,trace_digest=digest(data),warmup=warm,
            completed=completed,guard_abort=aborted,conservative_exclusion=pending,elapsed=float(steps[-1]['seconds']),
            held_samples=sum(int(r['paused'])for r in steps),min_ram=min(float(r['ram_GiB'])for r in steps),
            last_sample=steps[-1]))
    return dict(plan=digest('runs/'+label+'_plan.json'),completed=seen,episodes=blocks,
               missed=sorted(set(events)),scoring='count a guard-interrupted block as a miss for all three methods')


def run(label='r3race',partial=False):
    rec=evidence(label)
    if not partial:
        d=read('runs/'+label+'_review.json')
        assert d['plan']==rec['plan']and [k['pair']['tag']for k in d['pairs']]==rec['completed']
        groups=[]
        for j in (0,1):
            pairs=[x for x in d['pairs']if x['side']==j]
            assert len(pairs)==16
            for u in '057':
                def strict(x,k):
                    r=x['results'][k]
                    return r['timely']and r['hit']and x['pair']['tag']not in rec['missed']
                y=[r['results'][u]['score']for r in pairs]
                x=[r['results']['0']['score']for r in pairs]
                # Sensitivity to holding out either replication of each setting.
                blocks=[]
                for b in '01':
                    t=[r for r in pairs if r['pair']['tag'][0]==b]
                    assert len(t)==8
                    blocks.append(dict(replication=b,hits=sum(r['results'][u]['hit']for r in t),
                             strict=sum(strict(r,u)for r in t),mean=statistics.mean(r['results'][u]['score']for r in t)))
                result=dict(arm=u,side=j,replications=blocks,gain=1.-sum(y)/sum(x),
                    timely_strict=sum(r['results'][u]['timely']and r['pair']['tag']not in rec['missed']for r in pairs),
                    timely_all=sum(r['results'][u]['timely']for r in pairs),
                    hit_strict=sum(strict(r,u)for r in pairs),quality_hits=sum(r['results'][u]['hit']for r in pairs),
                    strict_gain=sum(strict(r,u)and not strict(r,'0')for r in pairs),
                    strict_loss=sum(not strict(r,u)and strict(r,'0')for r in pairs))
                groups.append(result)
                print(j,u,result['gain'],result['hit_strict'],result['quality_hits'],[t['hits']for t in blocks])
        rec['sensitivity']=groups
    print('completed',len(rec['completed']),'charged as failure',rec['missed'])
    out=Path('runs/'+label+('_partial.json'if partial else '_sensitivity.json'))
    out.write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

