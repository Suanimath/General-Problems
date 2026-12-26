"""Join one sealed prefix, the original search, its continuation and two audits.

No optimizer or optical kernel here. Rebuild the archive and hard resource
comparisons before examining independent image quality. The two F champions
must be nominated before the audits, even if a different lens images better.
"""
from gpu_records import *
from collections import Counter
from gpu_prefix import audit_packets
import os

def compiler_charge(training):
    """Charge every branch for the complete CPU-native build, paid once on this host."""
    file=Path(os.getenv('DG_BUILD_CHARGE',str(DATA/'LD01m/build.json')))
    record=read(file)
    keys=['build.sh','bundle.cpp','aimed_rim.hpp','catalog_tree.cpp','../joint_design/rays.cpp',
          'libdg.so','libbundle.so','libcatalog.so']
    require(set(keys)==set(record['hashes']) and len(record['commands'])==3,'build inventory')
    require(all(record['hashes'][k]==training[Path(k).name]for k in keys),'host libraries changed')
    require(min(record['wall'],record['cpu'])>0.,'positive host compilation')
    return dict(wall=record['wall'],cpu=record['cpu'],sha256=sha(file),compiler=record['compiler'])

def optical_descriptor(t,physical):
    signs=tuple(int(x>0.) for x in t['q'][:10])
    ids=tuple(t['ids'])
    if physical:ids=tuple(tuple(k)for k in catalog()[0][list(ids)])
    return signs+ids

def describe(items,threshold):
    def level(physical):
        rows={}
        for x in items:
            d=optical_descriptor(x,physical)
            rows[d]=min(x['F'],rows.get(d,np.inf))
        return dict(size=len(rows),below_template=sum(f<threshold for f in rows.values()),
                    # Fixed after the separate supervised four-template
                    # GPU replay in GD00ref. Does not enter the score.
                    below_local_context=sum(f<.00007274623520826801 for f in rows.values()))
    return dict(submissions=len(items),by_label=level(False),by_ior=level(True))

def same_device(rc,device):
    require(all(rc[k]==x for k,x in device.items()),'GPU, precision, release or package mismatch')

def audit_manifest(guard,rc,pairs):
    entries=read(guard/'attest.json')
    require(len(entries)*2==sum(x['designs']for x in rc['counts'].values()),'audit receipt count')
    for group,name in pairs:
        matches=[r for r in entries if (r['group'],r['label'])==(group.name,name)]
        require(len(matches)==1,'winner missing or duplicated')
        r=matches[0]
        require(r['pid']==rc['pid'] and r['design']==sha(group/'champion.json'),'audit identity')
        for k in ('author','verification'):
            current=guard/'audits'/group.name/name/(k+'.json')
            stored=group/'gpu_audit'/name/(k+'.json')
            require(sha(current)==r[k]['current'] and sha(stored)==r[k]['canonical'],'audit hashes')
            x,y=read(current),read(stored)
            for z in [x,y]:
                if k=='author':
                    for key in ('seconds','cpu'):z.pop(key)
                else:
                    for item in z['receipts']:
                        for key in ('kernel_event_ms','wall'):item.pop(key)
            require(x==y,'inconsistent audit replay')
    return entries

def audit(where,champion,label):
    d=where/'gpu_audit'/label
    score=read(d/'author.json')
    rec=read(d/'verification.json')
    require(all(score[key]==champion[key]for key in ('q','f','ids','free','F')),'audit not on the winner')
    require(score['F']==rec['F'] and score['delta']==0.,'non-reproducible final scalar')
    for stage in rec['receipts']:
        require(stage['dtype']=='float64' and stage['cuda_id']==0,'independent GPU mode')
    if rec.get('valid',False):
        require(rec['dropped']==0 and abs(rec['independent_F_error'])<1.e-10*max(1.,rec['F']),'independent reconstruction')
        require(len(rec['grid41']['angles'])==41 and rec['grid41']['ntrace']==168510,'shared aperture grid')
    result={k:v for k,v in rec.items()if not isinstance(v,(dict,list))}
    result.update(six=score['terms'],efl=score['efl'],sensor=score['sensor'],epd=score['epd'],
               q=champion['q'],ids=champion['ids'],audit_sha=sha(d/'verification.json'),
               replay_sha=sha(d/'author.json'),winner_sha=sha(where/'champion.json'))
    if 'max_poly_um'in rec['grid81']:result['fine_um']=rec['grid81']['max_poly_um']
    result['issues']={k:v['issue'] for k,v in rec.items() if isinstance(v,dict) and 'issue'in v}
    if 'quadrature'in rec:result['max_mtf_change']=np.max(rec['quadrature'])
    return result

def compare(root,prefix,branch,guard,verify_log,target):
    receipt=read(root/'receipt.json')
    orig=read(root/'records.json')
    before=verify(orig,tables(root/'history.csv'),template_tol=1.e-13)
    measured,f,g=audit_packets(receipt,orig['records'])
    ledger=read(root/'checked.json')
    require(f==ledger['actual_forward'] and g==ledger['actual_gradient'],'settled counts')
    if 'cut' in receipt:
        require(receipt['cut']==orig['cut'] and measured==receipt['observed_designs'],'prefix counters')
    else:
        require(measured==Counter({k:t['designs']for k,t in receipt['worker']['counts'].items()}),'full counters')
    prefix_state=read(prefix/'first.json')
    caps=read(prefix/'limits.json')
    origin=read(prefix/'gpu_origin.json')
    seed=before['seed']
    cfg=read(branch/'config.json')
    require(prefix_state==stage(orig['records'],seed) and cfg['origin']==origin,'prefix content')
    require(caps['first_sha256']==origin['input']==encode_hash(prefix_state) and
                  encode_hash(caps)==origin['limits'],'prefix hash')
    used=read(branch/'original.json')
    part=read(root/'portions.json')
    p,q=part['parts']
    device=origin['device']
    require(receipt['config']['device']==device and device['upstream']==UPSTREAM,'baseline device')
    require(used['seed']==seed and used['algorithm']==cfg['method'],'matched seed')
    require(q['n']==caps['calls'] and q['g']==caps['gradients'] and q['active_wall']==caps['wall_cap'] and
             q['cpu']==caps['cpu_cap'],'recomputed resource matching')
    require(before['cost']['calls']==part['full']==origin['total']==p['n']+q['n'] and
            before['cost']['jac']==p['g']+q['g'],'baseline counts')
    full_budget=bool(part['full']==25000000 and not receipt['config']['shortened'] and
                 int(orig['summary']['descriptor_optimizer_max_evals_per_descriptor'])==100000)
    for rows,detail in [(receipt['groups'][:1],p),(receipt['groups'][1:],q)]:
        stops=read(root/'hardware_cost.json')['used']['cooling_periods']
        paused=sum(max(0.,min(t['end'],b)-max(t['start'],a))for t in rows for a,b in stops)
        require(sum(t['cpu']for t in rows)==detail['cpu'] and sum(t['wall']for t in rows)==detail['wall'] and
          detail['cooling_s']==paused and detail['active_wall']==detail['wall']-paused,'measured group times')
    hw=resources(guard)
    rc=read(branch/'gpu.json')
    if used['count']==0:
        # No scored nomination. Require actual CUDA training evidence below.
        # The only eligible winner is the fully billed common prefix.
        require(not rc['counts'] and hw['active'] and hw['used']['status']==0 and hw['used']['pid']==rc['pid']
                and all(rc[k]==hw['hardware'][k]for k in ['uuid','model','driver','sm']),'empty-submission receipt')
    else:validate(rc,hw)
    same_device(rc,device)
    require(hw['hardware']['affinity']==origin['affinity']==read(root/'hardware_cost.json')['hardware']['affinity'],'host affinity')
    require(used['previous']==[] and not used['recovered'],'resume must be separately charged')
    cuda=read(branch/'cuda.json')
    require(cuda['device']==device['uuid'] and cuda['pid']==rc['pid'] and
            all(x['dtype']=='float64' and x['cuda_id']==0 for x in cuda['counts'].values()),'kernel receipt')
    require(cuda['kernels']['propagate']>0 and cuda['kernels']['slacks']>0,'training rays on GPU')
    if used['count'] and cfg['method'] in ('left','both','full'):
        key='mixed_metric' if cfg['version'].startswith('v3') else 'pair_metric'
        require(cuda['kernels'].get(key,0)>0,'material score on GPU')
    M=used['spent']
    bill=M['spent']
    sums=Counter()
    for k,v in M['by_stage'].items():sums.update(v)
    paired=sum(v.get('algebraic',0) for k,v in M['by_stage'].items() if k.endswith('/pairs'))
    dispatched=sum(cuda['counts'].get(k,{}).get('designs',0)for k in ('glass_pairs','mixed_pairs'))
    if cfg['method'] in ('left','both','full','single','nearest','direct','matrix','uncompensated'):
        require(paired==dispatched,'Cartesian pairs charged at actual size')
    cone_cost=sum(v.get('algebraic',0)for k,v in M['by_stage'].items() if k.endswith('/cone_passes'))
    require(cone_cost==cuda['counts'].get('cone_passes',{}).get('designs',0),'adaptive price cost')
    if cone_cost:
        require(cfg['version'].startswith('v4') and cuda['kernels'].get('cone_bound',0)>0,'CUDA dual bound')
    require(M['limits']==caps and all(sums[k]==bill[k]for k in ['calls','gradients','algebraic','rays','derivative_rays']),'stage ledger')
    paid=2*used['count']
    require(sum(x['designs']for x in rc['counts'].values())==paid,'unbilled or missing nominees')
    require(paid==sum(x.get('calls',0)for k,x in M['by_stage'].items()if k.endswith('/author_reserve')),'reservations')
    require(cuda['rays']+paid*FWD_RAYS==bill['rays'] and cuda['derivative_rays']==bill['derivative_rays'],'paid GPU rays')
    lanes=39*bill['derivative_rays']
    require(used['lanes_per_tangent']==39 and used['tangent_lane_bound']==lanes,'tangent charge')
    common=p['n']
    n=bill['calls']+bill['gradients']+bill['algebraic']
    build=compiler_charge(cfg['code'])
    tests=dict(calls=[n,q['n']],value_and_jac_rays=[bill['rays']+bill['derivative_rays'],q['n']*FWD_RAYS],
              gradients=[bill['gradients'],q['g']],derivative_rays=[bill['derivative_rays'],q['g']*FWD_RAYS],
              tangent_bound=[lanes,q['g']*FWD_RAYS],combined_bound=[lanes+bill['rays'],q['n']*FWD_RAYS],
              wall=[hw['used']['elapsed'],q['active_wall']],cpu=[hw['used']['cpu'],q['cpu']],
              wall_with_build=[hw['used']['elapsed']+build['wall'],q['active_wall']],
              cpu_with_build=[hw['used']['cpu']+build['cpu'],q['cpu']])
    passed=all(0<=x<=y for x,y in tests.values()) and used['within_time']
    require(q['n']==sum(v['n']for v in receipt['bills'][26:]) and q['g']==sum(v['grad']for v in receipt['bills'][26:]),
            'branch budget from underlying jobs')
    reads=read(branch/'reads.json')
    require(all(('LD01m/catalog.json'==k or k in {f'DG08/order_{t}.json'for t in [4,5,7]} or
            k in {prefix.name+'/'+t+'.json'for t in ['first','gpu_origin','limits']}) for k in reads),'outside data')
    require(all(prefix.name+'/'+t+'.json' in reads for t in ['first','limits','gpu_origin']),'unobserved reads')
    orig_candidates=[v['after']for v in orig['records']]
    original=read(root/'champion.json')['original']
    require(original['F']==before['after']==min(t['F']for t in orig_candidates) and original in orig_candidates,'archived F')
    proposals=read(branch/'candidates.json')
    more=[v['after']for v in prefix_state['first']]
    require(len(proposals)==len(used['scores'])==used['count'] and set(proposals)=={s[0] for s in used['scores']},'submissions')
    for name,value,err in used['scores']:
        t=proposals[name]
        f=read(branch/'author'/(name+'.json'))
        require(all(t[k]==f[k]for k in ['q','ids','free','f']) and f['F']==value and abs(value-t['F'])==err,'submission replay')
        more.append(dict(t,F=value))
    joint=read(branch/'champion.json')['joint']
    require(joint==min(more,key=lambda p:p['F']) and joint['F']==used['F'],'joint F champion')
    threshold=orig['meta']['baseline_loss']
    diversity=dict(original=describe(orig_candidates,threshold),joint=describe(more,threshold))
    # No optical score enters the checks above except the upstream scalar.
    ars=resources(verify_log)
    ar=read(verify_log/'gpu.json')
    validate(ar,ars);same_device(ar,device)
    require(sum(t['designs'] for t in ar['counts'].values())>=4,'audit scalar replay')
    require(ars['hardware']['affinity']==origin['affinity'],'audit affinity')
    manifest=audit_manifest(verify_log,ar,[(root,'original'),(branch,'joint')])
    ref=audit(root,original,'original')
    alt=audit(branch,joint,'joint')
    require(ref['source_sha256']==alt['source_sha256'],'independent code changed')
    ratios={k:alt[k]/ref[k]for k in ['F','max_poly_um','fine_um','avg_poly_um','real_max_poly_um','mtf50','mtf100']
             if ref.get(k) and alt.get(k) is not None}
    lower=ratios['F']<1.
    sharper=ratios.get('max_poly_um',np.inf)<1.
    # If the baseline has an unsupported field we do not divide by a failure.
    optical=bool(ref.get('max_poly_um') and alt.get('valid',False) and lower and sharper)
    win=bool(optical and passed)
    strict=bool(win and alt.get('real_valid',False) and ratios.get('fine_um',np.inf)<1.)
    out=dict(seed=seed,full=full_budget,development=seed==20260415,training_caps_pass=passed,
          source=UPSTREAM,settings=dict(version=cfg['version'],method=cfg['method'],cap=cfg['cap'],hash=encode_hash(cfg['code'])),
          uuid=device['uuid'],prefix_sha=origin['input'],budget=part['full'],tests=tests,
          actual=dict(original=before['cost'],original_f=1+p['f']+q['f'],shared_charged=common,alternative_n=common+n,
                    branch=bill,reason=used['reason'],submissions=len(proposals),max_replay_gap=used['max_abs_difference']),
          diversity=diversity,original=ref,joint=alt,ratio=ratios,F_improved=lower,sharpness_improved=sharper,
          original_valid=bool(ref.get('valid')),original_real_valid=bool(ref.get('real_valid')),
          paired_win=win,with_stop_and_fine=strict,
          both_physical_win=bool(strict and ref.get('real_valid') and ratios.get('real_max_poly_um',np.inf)<1.))
    out['groups']=dict(author=root.name,prefix=prefix.name,branch=branch.name)
    out['artifacts']={name:sha(path) for name,path in (
        ('author_input',root/'records.json'),('author_bills',root/'receipt.json'),('common',prefix/'first.json'),
        ('caps',prefix/'limits.json'),('joint_setup',branch/'config.json'),
        ('joint_cost',branch/'original.json'),('joint_prescriptions',branch/'candidates.json'),
        ('joint_source_reads',branch/'reads.json'),('joint_device',branch/'cuda.json'))}
    out['accounting']=dict(shared=p,suffix=q,author_cpu_by_group=p['cpu']+q['cpu'],
          author_wall_by_group=p['wall']+q['wall'],joint_supervised_wall=hw['used']['elapsed'],joint_cpu=hw['used']['cpu'],
          charged_build=build,joint_cooling=hw['cooling_s'],joint_by_group_with_common_wall=p['wall']+hw['used']['elapsed'],
          joint_by_group_with_common_cpu=p['cpu']+hw['used']['cpu'],independent_wall=ars['used']['elapsed'],
          independent_cpu=ars['used']['cpu'])
    save(target/'paired.json',out)
    save(branch/'hardware_cost.json',hw)
    save(target/'verification_cost.json',dict(resources=ars,device=ar,verified=manifest))
    print(seed,full_budget,passed,win,strict,ratios)
    return out

if __name__=='__main__':
    p=ArgumentParser()
    for k in ('root','prefix','branch','guard','verify_log','target'):p.add_argument(k,type=Path)
    compare(**vars(p.parse_args()))

