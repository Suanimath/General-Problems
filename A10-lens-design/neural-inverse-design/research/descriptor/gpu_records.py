"""Check immutable CUDA receipts, budgets and timings; export only the common prefix."""
from check_ldg import *
from ldg_split import stage,encode_hash
from gpu_ldg import hashfile
import statistics

# First reattachment in the development run, git 200c78d:gpu_rewatch.py
OBSERVER_V1='ad8ceb4395ff665f5e236567d69e11abe8851b107ad63803fd1452d285202cac'

def check_observer(where,rows,used):
    """Only LDG can finish by independently verified, same-process completion."""
    require(used['status']=='completed_by_worker' and used['reconstructed'] and used['reason'] is None,'observer stop')
    sup=read(where/'supervision.json')
    require(sha(where/'supervision.json')==used['supervision_sha'],'observer hash')
    stamp=read(where/'launch.json')
    ident=hashfile(stamp)
    require(sup['id']==ident and stamp['dispatch']=='cohort' and
           read(where/'finished.json')==dict(id=ident,complete=True),'worker completion')
    rc=read(where/'gpu.json')
    require(rc['pid']==sup['pid']==used['pid'] and all(rc[k]==v for k,v in stamp['device'].items()),'observer process')
    require(sup['exclusions']==used['cooling_periods'] and sup['origin']==used['start_monotonic'],'excluded intervals')
    require(sup['gaps'] and sup['gaps'][0]['after']==sup['previous_samples'],'first gap')
    lines=(where/'telemetry.jsonl').read_bytes().splitlines(keepends=True)
    require(hashlib.sha256(b''.join(lines[:sup['previous_samples']])).hexdigest()==sup['previous_sha'],'initial telemetry')
    for entry in sup['gaps']:
        i=entry['after'];a,b=entry['deducted']
        require(0<i<len(rows) and rows[i]['reattached'] and rows[i-1]['utc']==entry['last'] and
               entry['observer'] in (OBSERVER_V1,sha(ROOT/'gpu_rewatch.py')) and
               [a,b]in sup['exclusions'] and a<=sup['origin']+rows[i-1]['elapsed'] and
               b-a>=entry['resumed_at']-entry['last'] and rc['utc']>=entry['resumed_at'],'uncovered gap')
        if entry.get('isolated'):
            first=rows[entry['initial_sample']]
            require(first['isolated'] and first['data_disk_GiB']>=6 and
                    first['disk_GiB']>=2.5 and first['console_bytes']<2**20,'separate drive telemetry')
    require('pending' not in sup and all(a<b for a,b in sup['exclusions']) and
            all(b<=c for (_,b),(c,_) in zip(sup['exclusions'],sup['exclusions'][1:])),'nonoverlapping exclusions')
    require(all(t['elapsed']<=u['elapsed']for t,u in zip(rows,rows[1:])),'monotone readings')
    return sup

def resources(where):
    rows=[json.loads(t) for t in (where/'telemetry.jsonl').read_text().splitlines()]
    require(rows,'no telemetry')
    act=[r for r in rows if r['own_MiB'] and not r.get('cooling',False)]
    used=read(where/'usage.json')
    def summary(k):
        a=[float(r[k]) for r in act if r.get(k) is not None]
        return dict(n=len(a),minimum=min(a),median=statistics.median(a),maximum=max(a)) if a else dict(n=0)
    pause=sum(b['elapsed']-a['elapsed'] for a,b in zip(rows,rows[1:]) if b.get('cooling'))
    sup=check_observer(where,rows,used) if used.get('reconstructed') else None
    return dict(hardware=read(where/'hardware.json'),used=used,sampled=len(rows),active=len(act),observer=sup,
           shared_samples=sum(1 for t in act if t['other']),cooling_s=used.get('cooling_s',pause),
           cooling_estimate_s=pause,
           metrics={k:summary(k)for k in ['CPU_C','pinned_C','gpu_C','gpu_W','gpu_busy','own_MiB','own_sm_pct',
                  'other','sm_MHz','rss_MiB','ram_GiB','disk_GiB','cpu_busy']})

def validate(rc,rs):
    hw=rs['hardware']
    require(rc['backend']=='gpu' and rc['x64'] and rc['matmul']=='highest' and rc['tf32_override']=='0','device mode')
    require(all(rc[k]==hw[k] for k in ['uuid','model','driver','sm']),'hardware match')
    finished=rs['used']['status']==0 or (rs['used']['status']=='completed_by_worker' and
           rs.get('observer',{}).get('pid')==rc['pid'] and rs['used'].get('reconstructed'))
    require(rs['active'] and finished and rs['used']['pid']==rc['pid'],'GPU process')
    require(rc['counts'] and all(t['dtype']=='float64' and t['device']==rc['device'] for t in rc['counts'].values()),'receipt dtype')

def redact_de(dest,raw):
    # Early DE receipts predate UUID pseudonymization. Never edit raw files.
    if raw.startswith('sha256:'):return
    alias='sha256:'+hashlib.sha256(raw.encode('ascii')).hexdigest()
    for p in dest.glob('*.json'):
        s=p.read_text()
        if raw in s:p.write_text(s.replace(raw,alias))

def de_release(src,run,dest):
    rs=resources(run)
    rc=read(src/'gpu.json');v=read(src/'result.json')
    validate(rc,rs)
    require(v['nfev']==24240 and v['nit']==100 and v['reused']==0 and rc['counts']['DE_scalar']['designs']==24242,'DE count')
    x=np.load(src/'cache.npz',allow_pickle=False)['a']
    y=np.load(DATA/'LD01/cache.npz',allow_pickle=False)['a']
    require(x.shape==y.shape==(24240,25),'DE trajectory shape')
    same=(x[:,:-1]==y[:,:-1]).all(axis=1)
    err=abs(x[:,-1]-y[:,-1])/np.maximum(1.,abs(y[:,-1]))
    scores=err[same&np.isfinite(err)]
    perf=dict(common_candidates=int(sum(same)),first_difference=int(np.argmax(~same)) if not same.all() else None,
                max_scaled_delta=max(scores),p99=np.percentile(scores,99),
                nonfinite_changes=int(np.sum(same&(np.isfinite(x[:,-1])!=np.isfinite(y[:,-1])))),
                best_delta=v['F']-read(DATA/'LD01/result.json')['F'],best_at=int(np.nanargmin(x[:,-1])),
                hashes=dict(cpu=sha(DATA/'LD01/cache.npz'),gpu=sha(src/'cache.npz')))
    save(dest/'hardware_cost.json',rs)
    save(dest/'cpu_trajectory_check.json',perf)
    for name in ['gpu.json','result.json','candidates.json','config.json','progress.json','cache.npz']:
        shutil.copyfile(src/name,dest/name)
    shutil.copyfile(run/'telemetry.jsonl',dest/'upstream.jsonl')
    redact_de(dest,rc['uuid'])
    print(v['F'],v['matches_display'],perf)

def author_release(src,dest):
    rs=resources(src)
    rc=read(src/'gpu.json')
    validate(rc,rs)
    info=read(src/'launch.json')
    require(hashfile(info)==read(src/'finished.json')['id'],'launcher id')
    if info.get('journal'):
        from gpu_settlement import settle
        settlement=settle(src,rs,rc,info)
        save(dest/'settlement.json',settlement)
        rs['journal_summary']=dict(physical_segments=1+len(settlement['segments']),
            proof=sha(dest/'settlement.json'),disjoint=settlement['disjoint'])
    report=record(src,dest)
    checked=verify(report,tables(dest/'history.csv'),template_tol=1.e-13)
    dp=locate(src,'subprocess_io')
    rows=report['records']
    bills=[];nforward=ngrad=nsearch=0
    for i in range(len(rows)+1):
        p=dp/f'job_{i:05d}'
        bill=read(p.with_suffix('.receipt.json'))
        require(bill['id']==hashfile(info) and bill['in_hash']==sha(p.with_suffix('.in.json')) and
                bill['out_hash']==sha(p.with_suffix('.out.json')),'job receipt')
        if i:
            v=rows[i-1]
            require(bill['n']==v['evaluations_used'] and bill['grad']==v['post_optimization_gradient_evaluations_used'],'billing disagreement')
            nsearch+=bill['n'];ngrad+=bill['grad'];nforward+=bill['forward']
        else:
            require(sum(bill['gpu_counts'].values())==1,'one template')
            nforward+=1
        bills.append(bill)
    cost=checked['cost']
    require(nsearch==cost['calls'] and ngrad==cost['jac'] and cost['forward_min']<=nforward<=cost['forward_max'],'budget')
    groups=[read(t) for t in sorted(dp.glob('group_*.done.json'))]
    if info['dispatch']=='cohort':
        require([j for g in groups for j in g['indices']]==list(range(1,len(rows)+1)),'groups')
        for g in groups:
            used=sum(bills[i]['gpu_counts']['search_shared'] for i in g['indices'])
            require(used==g['progress']['batch_values'] and used==g['progress']['reused']+g['progress']['new'],'shared batches')
            file=dp/f"group_{g['indices'][0]:05d}.bin"
            require(sha(file)==g['tape_hash'],'group signature')
    if info['dispatch']=='cohort' and not (src/'segments.json').exists():
        from gpu_tape import check as check_tape
        check_tape(src,dest/'packet_check.json',True)
    actual=rc['counts']
    seen=sum(t['designs'] for k,t in actual.items() if not k.startswith('gradient'))
    jac=sum(t['designs'] for k,t in actual.items() if k.startswith('gradient'))
    if not (src/'segments.json').exists():
        require(nforward==seen and ngrad==jac,f'GPU calls actually observed {seen} {jac} expected {nforward} {ngrad}')
    checked.update(template=report['meta']['baseline_loss'],actual_forward=nforward,actual_gradient=ngrad,
                   forward_rays=nforward*FWD_RAYS,gradient_rays=ngrad*FWD_RAYS,rect_forward=nforward*MASKED_RAYS,
                   rect_gradient=ngrad*MASKED_RAYS)
    checked['best_index']=min(report['winners'],key=lambda i:rows[i-1]['after']['F'])
    best=rows[checked['best_index']-1]['after']
    if info.get('tape'):
        for i in range(1,len(rows)+1):
            path=dp/f'job_{i:05d}.out.npz'
            a=np.load(path,allow_pickle=False)['trace']
            require(a.shape==(bills[i]['n'],19) and
                    hashlib.sha256(np.ascontiguousarray(a[:,:18]).tobytes()).hexdigest()==bills[i]['proposals'],
                    'paid short-run tape')
            (dest/'tape').mkdir(exist_ok=True)
            shutil.copyfile(path,dest/'tape'/path.name)
    save(dest/'champion.json',{'original':best})
    save(dest/'checked.json',checked)
    save(dest/'hardware_cost.json',rs)
    save(dest/'receipt.json',dict(groups=groups,bills=bills,worker=rc,config=info))
    print('actual',nforward,ngrad,'best',checked['best_index'],best['F'])
    return report

def split_gpu(root,dest):
    table=read(root/'records.json')
    config=read(root/'receipt.json')
    records=table['records']
    launch=config['config']
    require(launch['upstream']==UPSTREAM and launch['mode']=='full' and launch['dispatch']=='cohort','official cohort')
    groups=config['groups']
    require(groups[0]['indices']==list(range(1,26)) and len(groups)>1,'at least two generations')
    bills=config['bills']
    require(not any(g['progress']['reused'] for g in groups),'legacy replay needs separate accounting')
    if launch.get('journal'):
        proof=read(root/'settlement.json')
        require(read(root/'hardware_cost.json')['journal_summary']['proof']==sha(root/'settlement.json') and
                proof['disjoint'] and proof['all_calls']=={k:x['designs'] for k,x in config['worker']['counts'].items()},
                'settled physical GPU calls')
    full=int(table['summary']['max_evals'])
    first=stage(records,int(table['summary']['seed']))
    suffix=job_cost(records[25:])
    require(first['budget']['calls']+suffix['calls']==full,'segmentation error')
    pauses=read(root/'hardware_cost.json')['used']['cooling_periods']
    cuts=[]
    for name,l in [('common',groups[:1]),('remaining',groups[1:])]:
        u=sum(g['cpu'] for g in l);w=sum(g['wall'] for g in l)
        paused=sum(max(0.,min(g['end'],b)-max(g['start'],a))for g in l for a,b in pauses)
        require(w>paused,'group times')
        js=[j for g in l for j in g['indices']]
        cuts.append(dict(name=name,cpu=u,wall=w,cooling_s=paused,active_wall=w-paused,batch_wall=sum(g['progress']['batch_wall'] for g in l),
                    first_job=min(js),last_job=max(js),f=sum(bills[i]['forward'] for i in js),
                    n=sum(bills[i]['n'] for i in js),g=sum(bills[i]['grad'] for i in js)))
    detail=cuts[1]
    require(detail['n']==suffix['calls'] and detail['g']==suffix['jac'],'segmentation costs')
    limits=dict(first_sha256=encode_hash(first),calls=detail['n'],gradients=detail['g'],
                cpu_cap=detail['cpu'],wall_cap=detail['active_wall'])
    save(dest/'first.json',first);save(dest/'limits.json',limits)
    save(dest/'gpu_origin.json',dict(input=encode_hash(first),limits=encode_hash(limits),total=full,
               device=launch['device'],affinity=launch['affinity'],dispatch=launch['dispatch'],upstream=launch['upstream']))
    save(root/'portions.json',dict(parts=cuts,template=1,full=full))
    print('split',first['seed'],limits)

def compare_tape(left,right,out):
    d,e=[locate(x,'subprocess_io') for x in (left,right)]
    rows=[]
    for f in sorted(d.glob('job_*.out.npz')):
        g=e/f.name
        v=f.name[:9]
        key=v+'.in.json'
        if not g.exists() or sha(d/key)!=sha(e/key):
            rows.append(dict(job=v,same_input=False));continue
        x,y=(np.load(q,allow_pickle=False)['trace'] for q in [f,g])
        require(x.shape==y.shape,'same number of calls')
        same=np.all(x[:,:-1]==y[:,:-1],axis=1)
        loc=np.flatnonzero(~same)
        diff=np.abs(x[same,-1]-y[same,-1])
        err=diff/np.maximum(1.,np.abs(x[same,-1]))
        a,b=[read(k/(v+'.out.json')) for k in [d,e]]
        rows.append(dict(job=v,same_input=True,matched=int(sum(same)),n=len(y),
           first_divergence=int(loc[0]) if len(loc) else None,different_values=int(np.count_nonzero(diff)),
           rank_positions_changed=int(np.count_nonzero(np.argsort(x[:,-1],kind='stable')!=np.argsort(y[:,-1],kind='stable'))),
           absolute=max(diff),scaled=max(err),q99=np.percentile(err,99),
           search=[a['bipop_objective_value'],b['bipop_objective_value']],post=[a['objective_value'],b['objective_value']],
           max_pre_theta=float(np.max(abs(np.array(a['bipop_result']['raw_theta'])-b['bipop_result']['raw_theta']))),
           max_theta=float(np.max(abs(np.array(a['raw_theta'])-b['raw_theta']))),
           gradients=[a['post_optimization_gradient_evaluations_used'],b['post_optimization_gradient_evaluations_used']]))
    require(rows,'no tape')
    if len(rows)==4 and sum(t.get('n',0) for t in rows)==8192:
        old=read(DATA/'LD00p/records.json')['records']
        compare=[]
        for i,j in enumerate(old,1):
            new=read_one(d/f'job_{i:05d}.in.json')
            require(new['input_sha256']==j['input_sha256'] and new['descriptor']==j['descriptor'],'same migration job')
            row=dict(job=i)
            for k in ('before','after'):
                v=new[k];t=j[k]
                row[k]=dict(same_glass=v['ids']==t['ids'],max_abs_geometry=np.max(abs(np.array(v['q'])-t['q'])),
                    F_change=v['F']-t['F'],ratio=v['F']/t['F'])
            compare.append(row)
        save(out/'cpu_migration.json',compare)
    save(out/'trajectory.json',rows)
    print(len(rows),sum(r.get('matched',0)for r in rows),'same input points')

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('action',choices=['author','de','split','compare'])
    p.add_argument('src',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('extra',type=Path,nargs='?')
    a=p.parse_args()
    if a.action=='de':de_release(a.src,a.extra,a.dest)
    elif a.action=='author':author_release(a.src,a.dest)
    elif a.action=='compare':compare_tape(a.src,a.extra,a.dest)
    else:split_gpu(a.src,a.dest)

