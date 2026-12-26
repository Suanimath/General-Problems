"""Summarize supervised job costs, including failed and exploratory launches.

Inputs are local guard logs. No CUDA import, process start or optical data.
The sum is elapsed process time, not dedicated GPU utilization or energy.
"""
import csv,json,hashlib,re,math,statistics
from datetime import datetime,timezone
from pathlib import Path
from argparse import ArgumentParser
from base_dg import save,read,require
from collections import Counter

def hash_id(s):
    if s is None or s.startswith('sha256:'):return s
    return 'sha256:'+hashlib.sha256(s.encode('ascii')).hexdigest()

def one(path,category):
    run=read(path/'usage.json')
    raw=read(path/'hardware.json')
    source=path/'telemetry.jsonl'
    data=[json.loads(x) for x in source.read_text().splitlines()]
    require(data and all(t['elapsed']<=u['elapsed'] for t,u in zip(data,data[1:])),'clock')
    s=[x for x in data if x['own_MiB'] and not x.get('cooling')]
    busy=[x['own_sm_pct']for x in s if x.get('own_sm_pct') is not None]
    def metric(k,method=max):
        vals=[x[k]for x in data if x.get(k) is not None]
        return method(vals) if vals else None
    pause=sum(b['elapsed']-a['elapsed'] for a,b in zip(data,data[1:]) if b.get('cooling'))
    exact='cooling_s'in run and not run.get('reconstructed')
    recovered=run.get('reconstructed',False)
    gaps=[]
    if recovered:
        from gpu_records import check_observer
        gaps=check_observer(path,data,run)['gaps']
    return dict(job=path.name,kind=category,start_utc=datetime.fromtimestamp(data[0]['utc'],timezone.utc).isoformat(),
        code=run['status'],reason=run.get('reason'),measured_wall_s=run['elapsed'],measured_cpu_s=run['cpu'],
        cooling_s=run.get('cooling_s',pause),exact_cooling=exact,
        cpu_source=run.get('cpu_kind','supervisor'),deducted_observation_gaps_s=sum(b-a for a,b in (q['deducted']for q in gaps)),
        max_gpu_C=metric('gpu_C'),peak_board_W=metric('gpu_W'),max_cpu_C=metric('CPU_C'),max_bound_core_C=metric('pinned_C'),
        max_sample_MiB=metric('own_MiB'),min_free_ram_GiB=metric('ram_GiB',min),
        min_free_project_GiB=metric('disk_GiB',min),min_free_log_GiB=metric('data_disk_GiB',min),
        min_free_system_GiB=min(t.get('system_GiB',t['disk_GiB'])for t in data),
        separate_samples=sum(t.get('isolated',False) for t in data),
        gpu_samples=len(s),shared_samples=sum(t['other']>0 for t in s),
        median_other_processes=statistics.median(t['other']for t in s) if s else None,
        process_samples=len(busy),median_process_busy_pct=statistics.median(busy) if busy else None,
        uuid=hash_id(raw.get('uuid')),telemetry_sha256=hashlib.sha256(source.read_bytes()).hexdigest())

def run(logs,mapping,where,complete=False):
    lines=Path(mapping).read_text().splitlines()
    index={}
    for row in lines:
        if not row or row.startswith('#'):continue
        job,cat=row.split()
        require(re.fullmatch('[a-zA-Z][a-zA-Z0-9_-]*',job) and job not in index,'unique job')
        require(cat in ('qualification','calibration','author_dev','joint_dev','ablation','author_holdout',
                        'joint_holdout','verification','failed','harness','replay','checkpoint'),'job class')
        index[job]=cat
    all_cases={p.parent.name for p in logs.glob('*/usage.json')if (p.parent/'telemetry.jsonl').exists()}
    require(set(index)<=all_cases,'missing receipt')
    if complete:
        require(set(index)==all_cases,'missing classifications '+str(sorted(all_cases-set(index))))
        require(all((p.parent/'usage.json').is_file()for p in logs.glob('*/telemetry.jsonl')),'unfinished job')
    rows=[one(logs/s,cat)for s,cat in index.items()]
    rows.sort(key=lambda r:r['start_utc'])
    sums={}
    for v in rows:
        if v['kind']=='checkpoint':
            require(v['code']==75 and (logs/v['job']/'journal_stop.json').is_file(),'cooperative checkpoint')
        else:require((v['code'] in (0,'completed_by_worker'))==(v['kind']!='failed'),'separate failed attempts')
        k=v['kind']
        if k not in sums:sums[k]=Counter()
        for category in (k,'all'):
            if category not in sums:sums[category]=Counter()
            d=sums[category]
            for field in ('measured_wall_s','measured_cpu_s','cooling_s','gpu_samples','shared_samples'):
                d[field]+=v[field]
            d['jobs']+=1
    require(len({r['uuid']for r in rows if r['gpu_samples']})<=1,'inconsistent GPU')
    path=Path(where)
    save(path/'totals.json',dict(totals=sums,complete=complete,records=rows,unclassified=sorted(all_cases-set(index))))
    with (path/'ledger.csv').open('w',newline='')as g:
        w=csv.DictWriter(g,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    (path/'labels.txt').write_text(''.join(d['job']+' '+d['kind']+'\n'for d in rows))
    print(len(rows),dict(sums['all']))
if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    for name in ('logs','mapping','where'):ap.add_argument(name,type=Path)
    ap.add_argument('--complete',action='store_true')
    a=ap.parse_args()
    run(**vars(a))

