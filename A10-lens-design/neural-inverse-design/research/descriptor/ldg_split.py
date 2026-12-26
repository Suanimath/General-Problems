"""Reduce a public LDG-EA run to its shareable prefix and resource caps.
Use with the official records, never a warm-start design from the DG campaigns.
The branch receives no remaining job's score, geometry or materials.
"""
from check_ldg import *
from argparse import ArgumentParser
def encode_hash(d):
    return hashlib.sha256(json.dumps(d,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
def stage(t,seed):
    q=[v for v in t if v['generation']==0]
    require(len(q)==25 and [r['index']for r in q]==list(range(1,26)),'one common full generation required')
    require(all(x['param']['run_seed']==seed for x in q),'seed match')
    return dict(scenario='DG99.5',seed=seed,upstream=UPSTREAM,budget=job_cost(q,True),
             first=[{k:r[k]for k in ('index','descriptor','before','after')}for r in q])
def early(src,folder,seed):
    # Development audit of a running origin. Candidates re-verified after completion.
    require(seed==20260415,'only the development seed may be inspected early')
    p=locate(Path(src),'subprocess_io')
    hist=tables(locate(Path(src),'history.csv'))
    require(len(hist)>=1,'incomplete generation')
    rows=[read_one(p/f'job_{j:05d}.in.json')for j in range(1,26)]
    for r in rows:r['generation']=0
    require(int(hist[0]['evaluations_used'])==sum(r['evaluations_used']for r in rows),'history')
    q=stage(rows,seed);save(folder/'first.json',q)
    S={}
    for r in rows:
        S[f"pre_{r['index']}"]=r['before']
        if r['after']['free']:S[f"post_{r['index']}"]=r['after']
    require(not (folder/'records.json').exists() and not (folder/'candidates.json').exists(),'early audit directory exists')
    save(folder/'candidates.json',S)
    print(encode_hash(q),len(S),q['budget'])

def boundary(src,folder,rows,workers):
    # The next input is written after completion of the full generation.
    # Estimate the elapsed time on telemetry's clock and use the affinity bound
    # rather than clipping a busy per-process CPU sample to an exact time.
    p=locate(Path(src),'subprocess_io')
    times=(src/'telemetry.jsonl')
    events=[json.loads(t)for t in times.read_text().splitlines()]
    end=events[-1]
    start=times.stat().st_mtime-end['elapsed']
    after=(p/'job_00026.in.json').stat().st_mtime-start
    before=max((p/f'job_{j:05d}.out.json').stat().st_mtime-start for j in range(1,26))
    require(after>=before-.01 and before>0. and after<end['elapsed'],'generation timestamps')
    hits=[t for t in events if t['elapsed']>=after]
    require(len(hits)>0,'telemetry')
    sample=hits[0]
    # At most workers CPU seconds per second of wall time under parent taskset.
    # Extra 10 seconds absorb absolute/monotone clock alignment and process launch.
    upper=workers*(after+10.)
    require(sample['cpu']<=upper+5.*workers,'unexpected affinity')
    r=read(src/'usage.json')
    return dict(first_complete_s=before,next_submitted_s=after,near_cpu_s=sample['cpu'],
             prefix_cpu_upper_s=upper,suffix_cpu_lower_s=max(0.,r['cpu']-upper),
             suffix_wall_lower_s=max(0.,r['elapsed']-after-10.),
             host=dict(elapsed=r['elapsed'],cpu=r['cpu'],peak_rss_sample_mib=r['peak_sampled_mib'],
              throttle_pause_samples=sum(v['paused']for v in events),
              max_temperature=max(v['temperature']for v in events),
              min_available_gib=min(v['free_GiB']for v in events),min_disk_gib=min(v['disk_GiB']for v in events)))
def split(src,folder,workers):
    d=read(folder/'records.json');s=d['summary']
    require(int(s['lambda'])==25 and int(s['max_evals'])==25000000 and workers==int(s['descriptor_workers']),'full')
    require(not (folder/'reused.jsonl').exists(),'for resumed runs use cumulative segment time accounting')
    rows=d['records'];seed=int(s['seed']);x=stage(rows,seed)
    if (folder/'first.json').exists():
        require(read(folder/'first.json')==x,'early audit changed')
    save(folder/'first.json',x)
    suffix=job_cost(rows[25:])
    costs=boundary(src,folder,rows,workers)
    limits=dict(first_sha256=encode_hash(x),calls=suffix['calls'],gradients=suffix['jac'],
                cpu_cap=int(costs['suffix_cpu_lower_s']),wall_cap=int(costs['suffix_wall_lower_s']))
    save(folder/'limits.json',limits);save(folder/'segments.json',costs)
    if (src/'launch.json').exists():shutil.copyfile(src/'launch.json',folder/'launch.json')
    print(folder.name,limits)
if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('source',type=Path)
    ap.add_argument('name')
    ap.add_argument('--workers',type=int)
    ap.add_argument('--early',action='store_true')
    a=ap.parse_args()
    if a.early:early(a.source,DATA/a.name,20260415)
    else:split(a.source,DATA/a.name,a.workers)

