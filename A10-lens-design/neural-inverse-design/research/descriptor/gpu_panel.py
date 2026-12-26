"""Freeze a development choice and build one paired table per held-out budget.

Host-only statistics on submitted GPU records. Statistical unit = random seed.
No treating generations, fields, rays, designs or ablations as replications.
"""
from gpu_compare import *
from gpu_runtime import fingerprint
from scipy.stats import t,binomtest
from datetime import datetime,timezone
from argparse import ArgumentParser
import subprocess
HOLDOUT=(20260416,20260417,20260418,20260419)
EXTRA_SHORT=(20260420,20260421,20260422,20260423)
SHORT=5000000
SUMMARY=('F','max_poly_um','fine_um','avg_poly_um','real_max_poly_um','max_lateral_um','max_distortion','mtf50','mtf100')

def measure_id():
    return fingerprint(['gpu_compare.py','gpu_verify.py','gpu_wave.cu','gpu_score.py','wave.cpp','aim.hpp',
        'gpu_runtime.py','gpu_records.py','gpu_prefix.py','gpu_ldg.py','gpu_cohort.py','gpu_journal.py','gpu_settlement.py','ldg_cli.py',
        'check_ldg.py','record_ldg.py','gpu_rewatch.py','gpu_guard.py','ldg_split.py','gpu_protocol.md','ldg_protocol.md','numpy_dg.py','numpy_field.py',
        'quality_dg.py','gpu_panel.py',DATA/'LD01m/catalog.json',*[DATA/f'DG08/order_{k}.json'for k in (4,5,7)]])

def git():
    return subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()

def locate_case(case):
    g=case['groups']
    return [DATA/g[key]for key in ('author','prefix','branch')]

def frozen(target,pairs):
    from gpu_joint import code_id
    require(not target.exists(),'use a fresh lock')
    model=encode_hash(code_id())
    choices={}
    for p in pairs:
        q=read(p/'paired.json')
        require(q['development'] and q['seed']==20260415 and q['training_caps_pass'],'development only')
        require(q['settings']['hash']==model,'training code changed since this candidate was run')
        a,b,c=locate_case(q)
        device=read(b/'gpu_origin.json')['device']
        require(device['uuid']==q['uuid'] and q['source']==UPSTREAM,'device')
        budget=str(q['budget'])
        require(budget not in choices,'one primary choice per budget')
        conf=read(c/'config.json')
        require(encode_hash(conf['code'])==model and sha(c/'config.json')==q['artifacts']['joint_setup'],'source hash')
        choices[budget]=dict(settings=q['settings'],device=device,development=p.name,
                 development_sha=sha(p/'paired.json'),full=q['full'],affinity=conf['origin']['affinity'])
    require(choices,'no registered data')
    state=dict(seeds=HOLDOUT,supplement_5M=EXTRA_SHORT,development_seed=20260415,unit='single independent seed',choices=choices,upstream=UPSTREAM,
           git_commit=git(),created=datetime.now(timezone.utc).isoformat(),checks=measure_id(),
           primary='same winner, lower author F and lower 41-field worst common-centroid RMS, valid joint, all hard caps',
           secondary='81-field and actual stop, nominal signed OTF diagnostics, sample throughput and clearance',
           subsequent='Only predeclared budget cases. No pooling budgets or development. Log-ratio intervals are descriptive.')
    save(target,state)
    print('frozen',sha(target),list(choices))

def gate(lock,prefix):
    from gpu_joint import code_id
    z=read(lock)
    src=read(prefix/'gpu_origin.json')
    seed=read(prefix/'first.json')['seed']
    require(z['seeds']==list(HOLDOUT) and z['supplement_5M']==list(EXTRA_SHORT) and
            (seed in HOLDOUT or (src['total']==SHORT and seed in EXTRA_SHORT)),'held-out input')
    q=z['choices'][str(src['total'])]
    require(q['device']==src['device'] and src['affinity']==q['affinity'] and src['upstream']==z['upstream']==UPSTREAM,'device')
    require(encode_hash(code_id())==q['settings']['hash'] and z['checks']==measure_id(),'unfrozen implementation')
    require(sha(DATA/q['development']/'paired.json')==q['development_sha'],'development source')
    require(src['input']==encode_hash(read(prefix/'first.json')) and src['limits']==encode_hash(read(prefix/'limits.json')),'split')
    print('approved',seed,q['settings'])
    return q['settings']

def moments(x):
    x=np.asarray(x,float)
    if not len(x):return dict(n=0)
    require(np.isfinite(x).all(),'nonfinite statistic')
    return dict(n=len(x),mean=float(np.mean(x)),median=float(np.median(x)),sd=float(np.std(x,ddof=1))if len(x)>1 else None,
                minimum=float(x.min()),maximum=float(x.max()))

def compare_values(rows,k):
    common=[a for a in rows if all(a[who].get(k) is not None for who in ['original','joint'])]
    a=np.asarray([v['original'][k]for v in common])
    b=np.asarray([v['joint'][k]for v in common])
    ok=(a>0.)&(b>0.)
    r=b[ok]/a[ok]
    v=np.log(r)
    result=dict(paired=[s['seed']for s in common],positive=[s['seed']for s,p in zip(common,ok)if p],
             original=moments(a),joint=moments(b),difference=moments(b-a),ratio=moments(r),
             geometric_ratio=float(np.exp(v.mean())) if len(v) else None,log_t_95=None)
    # Descriptive, pointwise interval assuming iid normal seed log ratios.
    if len(v)>=2:
        margin=t.ppf(.975,len(v)-1)*np.std(v,ddof=1)/np.sqrt(len(v))
        result['log_t_95']=np.exp([v.mean()-margin,v.mean()+margin])
    return result

def diversity(cases):
    ref=[];more=[];threshold=set()
    for y in cases:
        a,b,c=locate_case(y)
        q=read(a/'records.json')
        orig=[v['after']for v in q['records']]
        threshold.add(q['meta']['baseline_loss'])
        start=[v['after']for v in read(b/'first.json')['first']]
        proposals=read(c/'candidates.json')
        # Use the author's actual F, not the CUDA approximation in the search log.
        for name,v in proposals.items():
            x=read(c/'author'/(name+'.json'))
            require(all(x[k]==v[k]for k in ['q','ids','f','free']),'nominee')
            start.append(dict(v,F=x['F']))
        ref+=orig
        more+=start
        require(describe(orig,q['meta']['baseline_loss'])==y['diversity']['original'] and
                describe(start,q['meta']['baseline_loss'])==y['diversity']['joint'],'diversity reconstruction')
    require(len(threshold)==1,'template threshold')
    cutoff=next(iter(threshold))
    return dict(original=describe(ref,cutoff),joint=describe(more,cutoff),template=cutoff)

def panel(lock,dirs,output,extension=False):
    manifest=read(lock)
    require(manifest['seeds']==list(HOLDOUT) and manifest['supplement_5M']==list(EXTRA_SHORT) and manifest['upstream']==UPSTREAM,'study')
    require(manifest['checks']==measure_id(),'measurement code changed')
    table=sorted([(d,read(d/'paired.json'))for d in dirs],key=lambda o:o[1]['seed'])
    cases=[p for d,p in table]
    seeds=[q['seed']for q in cases]
    expected=HOLDOUT+EXTRA_SHORT if extension else HOLDOUT
    require(len(cases)>0 and len(set(seeds))==len(seeds) and set(seeds)<=set(expected),'unique held-out seeds only')
    totals={q['budget']for q in cases}
    require(len(totals)==1,'do not pool budgets')
    n=totals.pop()
    if extension:
        require(n==SHORT and tuple(seeds)==expected[:len(seeds)] and len(seeds)>len(HOLDOUT),'ordered extra short seeds only')
    check=manifest['choices'][str(n)]
    for q in cases:
        require(not q['development'] and q['settings']==check['settings'] and q['full']==check['full'],'frozen method')
        require(q['uuid']==check['device']['uuid'] and q['source']==UPSTREAM,'same platform')
        a,b,c=locate_case(q)
        require(read(b/'gpu_origin.json')['device']==check['device'],'precision')
        require(sha(a/'records.json')==q['artifacts']['author_input'] and sha(c/'config.json')==q['artifacts']['joint_setup'] and
            sha(c/'original.json')==q['artifacts']['joint_cost'] and sha(c/'candidates.json')==q['artifacts']['joint_prescriptions'],
            'changed source records')
        for worker,label in [(a,'original'),(c,'joint')]:
            h=worker/'gpu_audit'/label
            require(sha(h/'verification.json')==q[label]['audit_sha'] and
                    sha(h/'author.json')==q[label]['replay_sha'] and sha(worker/'champion.json')==q[label]['winner_sha'],
                    'changed optical audit')
        require(not q['paired_win'] or q['training_caps_pass'],'over-budget victory')
    eligible=[r for r in cases if r['training_caps_pass']]
    wins=sum(q['paired_win']for q in cases)
    possible=len(cases)
    all_four=set(HOLDOUT)<=set(seeds)
    both=[q for q in cases if q['original_valid'] and q['joint'].get('valid') and q['training_caps_pass']]
    ci=binomtest(wins,possible).proportion_ci(confidence_level=.95,method='exact')
    stats=dict(budget=n,full=check['full'],frozen=sha(lock),method=check['settings'],held_out=seeds,
              missing=sorted(set(expected)-set(seeds)),all_four=all_four,eligible=[r['seed']for r in eligible],
              supplemental=extension,all_planned=tuple(seeds)==expected,
              registered_order=list(expected),pairs={d.name:sha(d/'paired.json')for d,p in table},
              dual_wins=wins,denominator=possible,minimum_p=2.**(-possible),
              dual_fraction_exact_95=[float(ci.low),float(ci.high)],both_valid_within=len(both),
              dual_wins_both_valid=sum(r['paired_win']for r in both),
              valid_pair_metrics={k:compare_values(both,k)for k in SUMMARY},
              exact_one_sided_if_equal_odds=binomtest(wins,possible,.5,alternative='greater').pvalue,
              valid_baselines=sum(r['original_valid']for r in cases),
              valid_real_baselines=sum(r['original_real_valid']for r in cases),
              valid_joint=sum(bool(r['joint'].get('valid'))for r in cases),
              valid_real_joint=sum(bool(r['joint'].get('real_valid'))for r in cases),
              dual_and_stop_and_fine=sum(r['with_stop_and_fine']for r in cases),
              both_physical_win=sum(r['both_physical_win']for r in cases),
              metrics={k:compare_values(eligible,k)for k in SUMMARY},combined_archives=diversity(eligible)if eligible else None,
              interpretation='Descriptive only. Positive ratios only for geometric mean. Incomplete or mechanically invalid baselines listed separately.')
    save(output/'panel.json',stats)
    headers=['group','seed','cap','within','valid_original','valid_joint','real_original','real_joint','dual_win','both_physical_win']
    headers.extend(key+'_'+name for key in SUMMARY for name in ('original','joint','ratio'))
    headers.extend('use_'+key+'_'+name for key in cases[0]['tests']for name in ('joint','cap'))
    import csv
    with (output/'pairs.csv').open('w',newline='')as stream:
        w=csv.writer(stream,lineterminator='\n')
        w.writerow(headers)
        for d,q in table:
            a=q['original'];b=q['joint']
            v=[d.name,q['seed'],q['budget'],q['training_caps_pass'],q['original_valid'],b.get('valid',False),
               q['original_real_valid'],b.get('real_valid',False),q['paired_win'],q['both_physical_win']]
            for key in SUMMARY:
                x=a.get(key);y=b.get(key)
                v.extend((x,y,y/x if x and y is not None else None))
            for key in cases[0]['tests']:v.extend(q['tests'][key])
            w.writerow(v)
    print(n,stats['held_out'],wins,'of',possible,stats['exact_one_sided_if_equal_odds'])
    return stats

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    cmd=p.add_subparsers(dest='mode',required=True)
    for mode in ('freeze','gate','panel'):
        s=cmd.add_parser(mode)
        s.add_argument('lock',type=Path)
        if mode=='gate':s.add_argument('prefix',type=Path)
        else:
            if mode=='panel':
                s.add_argument('output',type=Path)
                s.add_argument('--extension',action='store_true',help='additional 5M seeds, combined short table only')
            s.add_argument('cases',type=Path,nargs='+')
    a=p.parse_args()
    if a.mode=='freeze':frozen(a.lock,a.cases)
    elif a.mode=='gate':gate(a.lock,a.prefix)
    else:panel(a.lock,a.cases,a.output,a.extension)

