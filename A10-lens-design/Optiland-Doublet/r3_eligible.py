"""Scan local locked doublet reports, then match their fields, hashes and exports.

A match checks data consistency. A separate run of the actual CLI verifies
the record-setting files. Sorting is independent of name and optical family.
"""
import json,runpy,math,statistics,sys
from collections import Counter
from hashlib import sha256
from pathlib import Path


def scan():
    compare=runpy.run_path('../Optiland-Results/verify.py')['compare']
    reports=sorted(Path('models').glob('*.report.json'));summary=Counter()
    rows=[]
    for f in reports:
        raw=f.read_bytes();d=json.loads(raw)
        label=f.name.removesuffix('.report.json')
        if not (d.get('challenge')=='doublet'and d.get('evaluator_version')=='2.1.0'
          and d.get('eligible')and d.get('official')and d.get('status')=='eligible'and not d.get('violations')):
            summary['outside_eligible_locked_set']+=1
            continue
        rms=1000*math.sqrt(statistics.fmean(q['rms_mm']**2 for q in d['field_metrics']))
        assert math.isfinite(d['score'])and math.isclose((rms/20)**2,d['score'],rel_tol=2.e-12,abs_tol=1.e-15)
        row=dict(name=label,score=d['score'],rms_um=rms,report=sha256(raw).hexdigest())
        path=f.with_name(label+'.optiland.json')
        if path.exists():
            b=path.read_bytes()
            try:
                score,N,h=compare('doublet',b,raw)
                assert score==d['score']and h==sha256(b).hexdigest()
                row.update(status='matched',design=h,rays=N)
            except (KeyError,ValueError)as exc:
                row.update(status='unmatched',error=str(exc))
        else:row.update(status='no_export')
        audit=Path('runs/independent_'+label+'.json')
        if audit.exists():
            a=json.loads(audit.read_bytes())
            assert a['locked_score']==d['score'],label
            row['independent_error']=abs(a['independent_score']-d['score'])
        summary[row['status']]+=1
        rows.append(row)
    rows.sort(key=lambda r:(r['score'],r['name']))
    assert sum(summary.values())==len(reports)
    assert rows[0]['status']=='matched'and rows[0]['independent_error']<1.e-11
    print(dict(summary),[(k['name'],k['score'])for k in rows[:5]])
    byname={r['name']:r for r in rows}
    for ref,cli in [('r3focus','r3_cli'),('r3limit','r3limit_cli')]:
        assert json.loads(Path('models/'+ref+'.report.json').read_bytes())==json.loads(Path('runs/'+cli+'.json').read_bytes())
        assert byname[ref]['independent_error']<1.e-11 and byname[ref]['status']=='matched'
    previous=byname['r3focus']['score'];alternative=byname['r3rearfit9']['score']
    assert alternative==.005149615093347841 and byname['r3rearfit9']['status']=='matched'
    return dict(reports=len(reports),summary=dict(summary),eligible=len(rows),rows=rows,
        focus=previous,initial_alternative=alternative,relative_excess=alternative/previous-1.,
        best=rows[0],submitted=byname['r2edge'],ratio_to_submitted=rows[0]['score']/byname['r2edge']['score'])


def main(label='r3eligible',verify=''):
    f=Path('runs/'+label+'.json');data=scan()
    if verify:
        assert verify=='verify'and data==json.loads(f.read_bytes())
        print('index verified')
    else:
        f.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main(*sys.argv[1:])

