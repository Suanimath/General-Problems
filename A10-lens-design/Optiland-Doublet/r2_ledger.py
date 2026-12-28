"""Recompute counts and cross checks from the stored raw files, without evaluating new designs."""
from pathlib import Path
from r2_scope import named_reports
import csv,json,hashlib,sys
import numpy as np


def record(src):
    return json.loads(Path(src).read_text())


def npz(name):
    return np.load("models/"+name+".npz")


def ledger(complete):
    counts=list(csv.DictReader(Path('runs/r2_scan_counts.csv').open()))
    groups=[]
    names=('free','Petzval','direct')
    for source,prefix in zip(names,('r2cg','r2pg','r2real')):
        rows=[v for v in counts if v['group']==source]
        assert len(rows)==(10 if source=='Petzval'else 2)
        trials=sum(int(v['proposals'])for v in rows)
        passed=sum(int(v['passed_geometry'])for v in rows)
        shortlist=0
        for k in (0,1):
            with npz(prefix+str(k))as f:shortlist+=len(f['z'])
        groups.append(dict(source=source,proposals=trials,pass_count=passed,starts=shortlist))
    finite=record("runs/r2_finite_search.json")
    with npz('r2frozen')as src:
        assert len(src['z'])==finite['count']
    groups.append(dict(source='finite',proposals=finite['geometry_tested'],
        pass_count=finite['geometry_passed'],starts=finite['count']))
    sums={k:sum(row[k]for row in groups)for k in ('proposals','pass_count','starts')}
    assert sums==dict(proposals=157449000,pass_count=8731706,starts=59539)
    for row in record("runs/r2_interfaces.json"):
        with npz(row['source'])as raw:
            assert int(raw['counts'][:,2].sum())==row['proposals']
            assert int(raw['counts'][:,3].sum())==row['pass_count']
            assert len(raw['z'])==row['starts']
        groups.append({k:row[k]for k in ('source','proposals','pass_count','starts')})
    sums={k:sum(row[k]for row in groups)for k in ('proposals','pass_count','starts')}
    assert sums==dict(proposals=224994000,pass_count=19765267,starts=72067)
    other={}
    for tag,expected in [('r2schur',16384),('r2active',9216),('r2silicastart',10500),
                         ('r2holdout',4608),('r2cond',8707)]:
        with npz(tag)as v:
            assert len(v['i'])==expected
            other[tag]=dict(starts=expected,discrete_pairs=len(np.unique(v['i'],axis=0)))
    with npz('r2matched')as src:assert len(src['long'])==4608
    with npz('r2silicafit_coarse')as src:assert len(src['i'])==10500
    assert other['r2holdout']['discrete_pairs']==1536 and other['r2silicastart']['discrete_pairs']==3000
    if complete:
        order=record("runs/r2_ordered.json")
        assert order['high_abbe_first']==1125750 and order['all_rows_verified']
        other['r2atlas']=dict(starts=order['high_abbe_first'],discrete_pairs=order['high_abbe_first'])
        with npz('r2latent')as src:
            pairs=src['i']
            initial_relaxed=int(src['diagnostic_only'][::3,2].sum())
            other['r2latent']=dict(starts=len(pairs),discrete_pairs=len(np.unique(pairs,axis=0)),
                             initial_relaxed_diagnostic_only=initial_relaxed)
            with npz('r2latentfit_coarse') as checked:
                assert np.array_equal(pairs,checked['i'])
        with npz('r2cond')as raw,npz('r2condfit_coarse')as fit:
            assert np.array_equal(raw['i'],fit['i'])
    scores=list(csv.DictReader(Path('runs/r2_scores.csv').open()))
    raw=record("runs/r2_validation.json")
    checked={n['name']for n in raw['validated']}
    assert len(scores)==len(checked)+2
    for r in scores:
        name=r['name']
        assert name in checked or name in ('plane','alt11')
        actual=record('models/'+name+'.report.json')
        payload=Path('models/'+name+'.optiland.json').read_bytes()
        assert hashlib.sha256(payload).hexdigest()==r['sha256']
        assert float(r['score'])==actual['score']
        direct=sum(float(r[t])**2 for t in ('rms0_um','rms15_um','rms3_um'))/(3*20.**2)
        assert abs(direct-actual['score'])<2.e-15
    assert min(scores,key=lambda a:float(a['score']))['name']=='r2edge'
    all_cases=record("runs/r2_finite.json")
    assert len(named_reports())==all_cases['designs']
    assert all_cases['exact_identities']==2*all_cases['designs']
    all_rows=list(csv.DictReader(Path('runs/r2_all.csv').open()))
    assert len(all_rows)==all_cases['designs']
    studies=[]
    for prefix,source in (('r2','r2shape'),('r2wide','r2wide'),('r2transport','r2transport')):
        doc=record('runs/'+prefix+'_continuation.json')
        n=doc['staged_seeds']
        assert n==len(npz(source)['i'])
        assert sum(row[2]for row in doc['schedule'])==72 and doc['schedule'][-1][3]==0
        with npz(prefix+'measured')as check:
            assert check['modes'].tolist()==[r['path']for r in doc['rows']]
            assert check['results'].shape==(len(doc['rows']),n,2)
        studies.append(dict(source=source,seeds=n,paired_methods=len(doc['rows']),
                           discrete_pairs=doc['ordered_pairs'],iterations_per_path=72,
                           stages=doc['schedule']))
    for sample in record('runs/r2case_samples.json')['pairs']:
        a,b=[next(r for r in all_rows if r['name']==sample[n])for n in ('reference','other')]
        assert a['first']==b['first']==sample['first'] and a['second']==b['second']==sample['second']
        assert abs(float(a['efl_mm'])-float(b['efl_mm']))<2.e-6
        assert (float(a['score'])>float(b['score']))==(sample['outcome']=='win')
    for f in ('r2_packages','r2_raw_ranks','r2_scores','r2_scan_counts','r2_all',
              'r2_matched_glasses','r2_controls','r2_continuation_groups'):
        r=list(csv.reader(Path('runs/'+f+'.csv').open()))
        assert all(len(v)==len(r[0])for v in r)
    summary=dict(full_reverse_included=complete,analytic=groups,analytic_totals=sums,other_gpu_starts=other,
             controlled_studies=studies,
             designs_eligible_this_round=len(checked),
             prior_prescriptions_reverified=len([k for k in checked if k.startswith('r2ref')]),
             all_eligible_including_round1=all_cases['designs'],
             complete_max_abs_independent_diff=max(abs(float(r['delta']))for r in all_rows),
             max_abs_independent_diff=max(abs(float(r['score'])-float(r['independent_score']))for r in scores),
             max_abs_native_diff=max(abs(float(r['score'])-float(r['native_score']))for r in scores),
             max_epd_deviation=max(abs(float(r['epd_mm'])-12.5)for r in scores))
    print(json.dumps(summary,indent=2))
    if complete:Path("runs/r2_ledger.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":ledger(sys.argv[1:]!=['checkpoint'])
