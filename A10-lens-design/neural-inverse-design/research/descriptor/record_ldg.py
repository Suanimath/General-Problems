"""Normalize unmodified upstream records, checking seed/descriptor/score alignment.
No private paths or application-specific exports are needed to recover a prescription.
"""
from base_dg import *
from argparse import ArgumentParser
import csv,json,hashlib,shutil
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tables(p):
    with p.open() as f:return list(csv.DictReader(f))
def ident(r):return tuple(int(v) for v in r['descriptor'])
def packed(d):
    v=np.asarray(d['raw_theta'],dtype=float)
    x,g=v[:-6],v[-6:].astype(int)
    desc=np.r_[x[:10]>0.,g].astype(int)
    require(len(x) in (18,19) and np.array_equal(desc,d['exported_descriptor']),'recoverable design')
    require(np.all(np.isfinite(x)) and np.all(g==v[-6:]) and min(g)>=0 and max(g)<len(catalog()[0]),'materials')
    return dict(q=x.tolist(),ids=g.tolist(),free=len(x)==19,f=CODE_F,F=d['objective_value'])
def read_one(ip):
    op=ip.with_name(ip.name.replace('.in.','.out.'))
    a=read(ip);q=a['payload'];v=read(op)
    require(a['mode']=='descriptor_search','mode')
    require(q['descriptor']==v['descriptor']==v['exported_descriptor']==v['bipop_result']['exported_descriptor'],'assignment')
    require(v['random_seed']==q['random_seed'] and 0<v['evaluations_used']<=q['maxfevals'],'job seed / count')
    b=packed(v['bipop_result']);t=packed(v)
    require(not b['free'] and b['F']==v['bipop_objective_value'],'bipop result')
    require(b['ids']==t['ids'] and b['q'][10:18]==t['q'][10:18],'fixed thickness and catalog')
    # A free sensor adds a vertex to the axis-thickness test. In particular
    # negative paraxial distances can make the two objective spaces differ.
    initial=v['initial_post_optimization_objective_value']
    require(t['F']<=initial+1.e-9*max(1.,initial),'degradation within post mode')
    keys=('evaluations_used','random_seed','internal_optimization_space','descriptor','objective_eval_time_seconds',
          'post_optimization_gradient_evaluations_used','post_optimization_time_seconds','total_runtime_seconds',
          'post_optimization_applied','initial_post_optimization_objective_value','algorithm_time_seconds')
    return dict(index=int(ip.name.split('.')[0].split('_')[1]),input_sha256=sha(ip),output_sha256=sha(op),
                param=q,before=b,after=t,paraxial_sensor=v['bipop_result']['detector_distance'],
                conversion_delta=initial-b['F'],**{k:v[k] for k in keys})
def locate(p,name):
    paths=list(Path(p).rglob(name));require(len(paths)==1,f'expected one {name}')
    return paths[0]
def record(src,dest):
    src=Path(src);dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    usage=read(src/'usage.json')
    if usage['status']=='completed_by_worker':
        from gpu_records import resources,validate
        from gpu_tape import check as verify_tape
        rs=resources(src)
        require(rs.get('observer') and rs['used']==usage,'missing observer chain')
        validate(read(src/'gpu.json'),rs)
        verify_tape(src,require_full=True)
    else:require(usage['status']==0,'unfinished source')
    dp=locate(src,'subprocess_io')
    meta=read(dp/'job_00000.out.json')
    hs=locate(src,'history.csv')
    hist=tables(hs);summary=tables(locate(src,'summary.csv'))[0]
    archive=tables(locate(src,'archive.csv'))
    rows=[read_one(p) for p in sorted(dp.glob('job_*.in.json')) if p.name!='job_00000.in.json']
    require(len(rows)==int(summary['descriptor_evaluations_used']),'incomplete jobs')
    prev=0;best={};q=0
    S={};by_job={}
    for entry in hist:
        end=int(entry['descriptor_evaluations_used'])
        for i in range(prev,end):
            r=rows[i];k=ident(r)
            r['generation']=int(entry['generation'])
            require(r['index']==i+1,'ordinals')
            if k not in best or r['after']['F']<best[k]:best[k]=r['after']['F']
            q+=r['evaluations_used']
            S[f'pre_{i+1}']=r['before']
            if r['after']['free']:S[f'post_{i+1}']=r['after']
            by_job[i+1]=r
        require(int(entry['evaluations_used'])==q and len(best)==int(entry['archive_size']),'history count')
        require(abs(float(entry['best_objective'])-min(best.values()))<1.e-10*max(1.,min(best.values())),'best')
        prev=end
    require(q==int(summary['evaluations_used'])==int(summary['max_evals']),'search limit')
    require(len(archive)==len(best),'unique descriptors')
    winners=[]
    for item in archive:
        k=tuple(json.loads(item['descriptor_json']))
        j=int(item['bipop_worker_job_index'])
        z=by_job[j]
        require(k==ident(z) and best[k]==float(item['objective_value'])==z['after']['F'],'archive winner')
        winners.append(j)
    total_g=sum(v['post_optimization_gradient_evaluations_used'] for v in rows)
    require(total_g==int(summary['post_optimization_gradient_evaluations_used']),'gradient count')
    h={k:v for k,v in summary.items() if 'path' not in k and '/' not in v and '\\' not in v}
    report=dict(meta=meta,upstream=UPSTREAM,summary=h,winners=winners,usage=usage,records=rows)
    save(dest/'records.json',report)
    save(dest/'candidates.json',S)
    shutil.copyfile(hs,dest/'history.csv')
    shutil.copyfile(src/'telemetry.jsonl',dest/'upstream.jsonl')
    if (dp/'reused.jsonl').exists():shutil.copyfile(dp/'reused.jsonl',dest/'reused.jsonl')
    print(len(hist),len(rows),len(best),q,total_g,min(r['before']['F']for r in rows),min(best.values()),flush=True)
    return report
if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('src',type=Path)
    parser.add_argument('name')
    args=parser.parse_args()
    record(args.src,DATA/args.name)
