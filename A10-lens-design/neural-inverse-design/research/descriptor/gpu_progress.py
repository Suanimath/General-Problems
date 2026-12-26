"""Print time and evaluation progress without exposing held-out scores."""
from pathlib import Path
from argparse import ArgumentParser
import json
import time
from statistics import median
from base_dg import read

def peek(p,default=None):
    try:return read(p)
    except (FileNotFoundError,json.JSONDecodeError):return default

def status(where):
    rec=peek(where/'launch.json',{})
    used=peek(where/'usage.json',{})
    final=peek(where/'finished.json',{})
    rows=(where/'telemetry.jsonl').read_text().splitlines()
    r={}
    for row in rows[-2:]:
        try:r=json.loads(row)
        except ValueError:pass
    age=max(0.,time.time()-r.get('utc',time.time()))
    result=dict(job=where.name,status=used.get('status'),finished=bool(final.get('complete') or used.get('status')==0),
                age_s=round(age,1),elapsed=int(used.get('elapsed',r.get('elapsed',0.))))
    result.update({k:r.get(k)for k in ('gpu_C','gpu_W','own_MiB','other','CPU_C','pinned_C','cooling','disk_GiB','system_GiB')})
    if not rec:return result
    opts=rec['options']
    n=int(opts[opts.index('--max-evals')+1])
    groups=sorted(where.rglob('group_*.done.json'))
    reports=[peek(g,{})for g in groups]
    spent=sum(v.get('n',0) for v in (peek(t,{}) for t in where.rglob('job_*.receipt.json')))
    if rec['dispatch']=='cohort':
        live=sorted(where.rglob('group_*.live.json'))
        if live and len(live)>len(groups):
            part=peek(live[-1],{})
            spent=sum(sum(g['actual'][k] for k in ('search_vmap','search_scalar')if k in g['actual'])for g in reports)
            spent+=part.get('batch_values',0)
            result.update(group_s=part.get('wall'),batch_s=part.get('batch_wall'),slots=part.get('queued'),
                          group_eta_s=part.get('estimated_remaining_group_s'))
    else:
        part=peek(where/'live.json',{})
        if 'job' in part and not list(where.rglob('job_%05d.receipt.json'%part['job'])):
            spent+=part['n']
    result.update(dispatch=rec['dispatch'],complete_groups=len(groups),observed_n=spent,limit=n)
    stamp=peek(where/'gpu.json',{})
    if stamp.get('utc') is not None:
        result['last_receipt_s']=round(time.time()-stamp['utc'],1)
    wall=result['elapsed']
    if reports and all(g.get('progress')for g in reports):
        values=sum(g['progress']['batch_values']for g in reports)
        measured=sum(g['wall']for g in reports)
        result['measured_generation_wall_s']=measured/len(reports)
        # Use the last three full generations and remaining proposals.
        # Do not subtract supervisor elapsed from active work. In particular,
        # a long pause would otherwise forecast zero time for a full group.
        stops=peek(where/'supervision.json',{}).get('exclusions',used.get('cooling_periods',[]))
        work=[]
        for g in reports[-3:]:
            lo,hi=g['start'],g['end']
            idle=sum(max(0.,min(hi,b)-max(lo,a))for a,b in stops)
            q=g['progress']['batch_values']
            if q and g['wall']>idle:work.append((g['wall']-idle)/q)
        if work:result['proposal_eta_h']=median(work)*max(0.,n-spent)/3600.
    if rec.get('dispatch')=='cohort' and live and len(live)>len(groups):
        result['batch_record_age_s']=max(0.,time.time()-live[-1].stat().st_mtime)
        if result.get('group_eta_s') is not None and result['group_eta_s']<10:
            result['stage']='final_packets_or_polish'
            result.pop('group_eta_s')
    if spent>0 and wall>0:
        result.update(mean_n_s=spent/wall,linear_eta_h=(n-spent)*wall/spent/3600.)
    return result

if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('run',type=Path)
    d=status(ap.parse_args().run)
    print(' '.join('%s=%s'%(k,round(v,3) if isinstance(v,float)else v) for k,v in d.items() if v is not None))

