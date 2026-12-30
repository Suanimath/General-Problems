"""Paired seeds under a strict process-CPU-time cutoff, with resumable blocks."""
from r5rest_engine import *
import r5rest_frozen
import hashlib,tempfile,platform
from pathlib import Path
KEYS=('f4n1','f4c','f4gAlt')
MODES=('siew','frozen','inverse','glass','raw','axial','full','colour','profile','blue','forced')
SEEDS=(31,71,123)
def digest(paths):
    return {p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}
def experiment(key,seed,method,seconds,trial,rev):
    stamp=dict(anchor=key,seed=seed,method=method,budget_cpu_s=seconds,rev=rev)
    path=trial/(f'{key}_{seed}_{method}.json')
    if path.exists():
        old=qc.read(path)
        assert old['config']==stamp
        return old
    work=Work(seconds)
    ranked,finish,log,pool_best=search(work,key,seed,method,seconds)
    dt=clock()-work.start
    realtime=time.monotonic()-work.wall
    # All sampled points are 3-colour, with a positive geometric reserve.
    # This is only a screen. Run the competition CLI separately on finalists.
    eligible=[z for z in finish if z.gap>=-5e-7 and z.distloss==0.]
    valid=sorted(eligible,key=lambda z:z.rms)
    completed=sorted(finish,key=lambda z:z.cost)
    result=dict(config=stamp,stats=work.stats,rays=count(),cpu_s=dt,wall_s=realtime,
                within_cap=dt<=seconds,reservoir_min=pool_best,
                coarse_best=ranked[0].rms if ranked else None,proxy_pass=len(valid),proxy_total=len(finish),
                proxy_rms_um=valid[0].rms if valid else None,
                ranked=[r.record() for r in ranked[:6]],
                completed=[r.record() for r in completed],
                audit_log=log)
    if not result['within_cap']:
        # Do not count any gains until the overshoot is disclosed.
        print('accounting overhang',key,method,dt-seconds,flush=True)
    tmp=path.with_suffix('.tmp')
    qc.save(tmp,result)
    tmp.replace(path)
    print(key,seed,method,round(dt,5),work.stats['outer'],work.stats['distinct'],
          len(valid),result['proxy_rms_um'],result['rays']['primary'],flush=True)
    return result
def summary(rows):
    out=[]
    for mode in sorted(set(q['config']['method'] for q in rows)):
        v=[a for a in rows if a['config']['method']==mode]
        scores=np.array([r['proxy_rms_um'] for r in v if r['proxy_rms_um'] is not None],float)
        s=lambda name:int(sum(r['stats'].get(name,0) for r in v))
        out.append(dict(method=mode,arms=len(v),valid_arms=len(scores),
                  eligible_screen=sum(r['proxy_pass'] for r in v),screen=sum(r['proxy_total'] for r in v),
                  cpu_s=sum(r['cpu_s'] for r in v),wall_s=sum(r['wall_s'] for r in v),
                  over_cap=sum(not r['within_cap'] for r in v),
                  jac=s('jacobians'),primary=sum(r['rays']['primary'] for r in v),
                  edge=sum(r['rays']['edge'] for r in v),aim=sum(r['rays']['aim_trials'] for r in v),
                  generated=s('generated'),restarts=s('regen'),accepted=s('valid_jump'),
                  trace_failed=s('invalid_trace'),unique=s('distinct'),bonded=s('bonded'),
                  proxy_best=float(scores.min()) if len(scores) else None,
                  proxy_median=float(np.median(scores)) if len(scores) else None))
    return out
def run(tag,seconds='10',keys=','.join(KEYS),seeds=','.join(map(str,SEEDS)),methods=','.join(MODES)):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    assert float(seconds)>=.45 and tag.isidentifier()
    keys=keys.split(',');seeds=list(map(int,seeds.split(',')));methods=methods.split(',')
    assert set(methods)<=set(MODES)
    trial=OUT/tag;trial.mkdir(exist_ok=True)
    versions=digest(['r5rest_inverse.py','r5rest_bench.py','r5rest_frozen.py','r5rest_engine.py','r5rest_chart.py','r5rest_trace.py','q4_core.py',
                     'p4_bond.py','q4_adj.cpp','adjoint.cu','q4_tune.py','q4_cpu.py','q4_adj.so',
                     'r5rest_runs/trace.so','glass.json','excluded.json','runs/q4_catalog.json',
                     *['models/'+k+ext for k in sorted(set(keys+['f4n1'])) for ext in ('.json','.report.json')]])
    spec=dict(methods=methods,keys=keys,seeds=seeds,seconds=float(seconds),hashes=versions,
              python=platform.python_version(),numpy=np.__version__,
              cpu=next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                       if s.startswith('model name')),affinity=list(os.sched_getaffinity(0)),nice=os.nice(0))
    rev=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    if (trial/'precommit.json').exists():assert qc.read(trial/'precommit.json')==spec
    else:qc.save(trial/'precommit.json',spec)
    rows=[]
    # Common setup covers no ranked sample and consumes no search cost.
    for seed in seeds:
        for key in keys:
            order=np.random.default_rng([seed,keys.index(key),713]).permutation(methods)
            for mode in order:
                rows.append(experiment(key,seed,str(mode),float(seconds),trial,rev))
                qc.save(trial/'summary.json',summary(rows))
    return rows
if __name__=='__main__':run(*sys.argv[1:])

