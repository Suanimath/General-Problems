"""Extract paired cold-proposal timing evidence, including job interruptions."""
import r3_neighbor as n
from collections import Counter
from pathlib import Path
import json,sys,csv


def inspect(label):
    plan=n.readfile('runs/'+label+'_plan.json')
    assert plan['sources']==n.fingerprint()
    observations=[];completed=[];maybe=[];hist=Counter()
    for f in sorted(Path('runs').glob(label+'Go*.log')):
        name=f.stem[len(label+'Go'):]
        start=int(name.split('try')[0])
        assert start in (0,16)
        keys=plan['rows'][start:start+16]
        lines=f.read_text().strip().splitlines()
        if not lines:continue
        failed=lines[-1]=='resource or time guard'
        if failed:lines.pop()
        warm=bool(lines and lines[0]=='warm')
        if warm:lines=lines[1:]
        telemetry=f.with_suffix('.csv')
        with telemetry.open()as r:mx=list(csv.DictReader(r))
        assert mx
        events=dict(file=f.name,hash=n.filehash(f),telemetry=n.filehash(telemetry),warmed=warm,
               interrupted=failed,rows=len(mx),held=sum(int(t['paused'])for t in mx),
               peak_cpu_C=max(float(t['cpu_C'])for t in mx),min_ram_GiB=min(float(t['ram_GiB'])for t in mx),
               peak_gpu_C=max(float(t['gpu_C'])for t in mx),peak_gpu_W=max(float(t['gpu_W'])for t in mx),
               span=float(mx[-1]['seconds']),reuse=[],finishes=[])
        j=0;batch=[]
        for line in lines:
            t=line.split()
            if not t:continue
            entry=keys[j];key=entry['key']
            if t[0]=='reuse':
                assert key==t[1]and not batch
                events['reuse'].append(key)
                j+=1
                continue
            assert t[0]==key and len(t)==7 and t[1]==entry['order'][len(batch)]
            batch.append(t)
            if len(batch)==4:
                events['finishes'].append(key)
                complete=Path('runs/'+label+'_'+key+'.json')
                if complete.exists():
                    saved=n.readfile(complete)
                    assert saved['trial']==entry
                    same=True
                    for trial in batch:
                        stem=label+trial[1]+'_'+key
                        path=Path('runs/'+stem+'.json')
                        d=n.readfile(path)
                        assert saved['files'][path.name]==n.filehash(path)
                        assert d['best']==float(trial[5])
                        assert [d[k]for k in ('candidates','breadth','unique')]==list(map(int,trial[2:5]))
                        same&=round(d['seconds'],3)==float(trial[6])
                    if same:
                        hist[key]+=1
                        completed.append(key)
                    else:
                        assert failed
                        maybe.append(key)
                j+=1
                batch=[]
        if failed and warm and j<len(keys):
            maybe.append(keys[j]['key'])
            events['pending']=keys[j]['key']
            events['incomplete_arms']=[v[1]for v in batch]
        if not failed:assert warm and j==16 and not batch
        observations.append(events)
    return plan,observations,hist,sorted(set(maybe))


def run(label='r3n8'):
    plan,logs,seen,maybe=inspect(label)
    assert seen==Counter(v['key']for v in plan['rows'])
    stats=n.readfile('runs/'+label+'_report.json')
    assert n.filehash('runs/'+label+'_plan.json')==stats['plan']
    details=[]
    for s in (0,1):
        direct=[0]*4;strict=[0]*4;late=[0]*4;returned=[0]*4
        for row in plan['rows']:
            key=row['key']
            if int(key[-3])!=s:continue
            r=n.readfile('runs/'+label+'_audit_'+key+'.json')
            assert r['input']['trial']==row
            for t in r['results']:
                arm=t['arm']
                hit=t['winner']['score']<plan['threshold']
                ontime=t['seconds']<=plan['cutoff']
                late[arm]+=int(not ontime)
                direct[arm]+=int(ontime and hit)
                strict[arm]+=int(ontime and hit and key not in maybe)
                returned[arm]+=int(t['from_transfer'])
        assert direct==stats['summary'][s]['timed']
        details.append(dict(side=s,timed=direct,all_interrupted_miss=strict,late=late,from_transfer=returned))
    doc=dict(plan=stats['plan'],observations=logs,missed_if_interrupted=maybe,completed=len(seen),summary=details)
    Path('runs/'+label+'_time.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    print(maybe,details)


if __name__=='__main__':run(*sys.argv[1:])

