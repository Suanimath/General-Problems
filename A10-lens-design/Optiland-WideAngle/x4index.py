"""Machine-readable inventory of the local spherical-stop confirmations.
Use the score only when an original report and an independently verified
file digest agree. No report is edited or inferred from an optimizer trace.
"""
from pathlib import Path
import csv,hashlib,json,sys

def collect(key):
    assert key.startswith('x4')
    name=Path('models/'+key+'.optiland.json')
    report=json.loads(Path('models/'+key+'.report.json').read_text())
    assert report['challenge']=='wide_angle' and report['evaluator_version']=='2.1.0'
    assert report['eligible'] and report['official'] and not report['violations']
    assert report['status']=='eligible' and not report['environment_warnings']
    def record(label,required=True):
        p=Path('runs/'+key+'_'+label+'.json')
        if required or p.exists():return json.loads(p.read_text())
        return {}
    audit=record('audit');rays=record('ray_audit');rim=record('fixed_rim')
    a=record('iso_256');flux=record('fresnel');angles=record('angles_61',False)
    dense=record('512')
    q=record('glassq',False)
    digest=hashlib.sha256(name.read_bytes()).hexdigest()
    assert audit['sha256']==rim['submission_sha256']==digest
    assert report['score']==audit['score']==a['source_official']
    assert abs(audit['autocorrelation']-report['score'])<1.e-10
    assert max(audit['max_mtf_difference'],audit['max_mtf_difference_dense'])<1.e-8
    dense_score=dense['score'][0]
    official_dense=report['mtf_convergence']
    dense_ref=sum((1.-v)**2 for q in ('dense_sagittal','dense_tangential')for v in official_dense[q])/8.
    assert abs(dense_ref-dense_score)<1.e-10
    geometry=audit['independent_check'];reverse=audit['reverse']
    grey=a['grey_positions'];bulk=a['states']['g'*len(grey)]
    abu=bulk['transmission_minimum']
    materials=json.loads(Path('models/'+key+'.json').read_text())['ids']
    green=[i+1 for i,m in enumerate(materials)if m=='MISC:Rubin-green']
    assert grey==[i+1 for i,m in enumerate(materials)if m=='MISC:Rubin-grey']
    channel=[min(values)for values in zip(*bulk['transmission'])]
    assert abs(min(channel)-abu)<1.e-12
    extra={}
    for case in ('holdout','replicate'):
        test=record(case,False)
        if test:
            assert test['sha256']==digest and test['case']==case
            assert test['number']==(512 if case=='holdout'else 2048)
        extra[case+'_diagnostics']=test.get('number')
        extra[case+'_passes']=test.get('counts',{}).get('passes')
        extra[case+'_median_worst_RMS_um']=test.get('stats',{}).get('max_RMS_um',[None]*3)[2]
    box=record('box',False);bounds=record('proof',False)
    if box:assert box['sha256']==digest and box['mode']=='certified'
    if bounds:assert bounds['sha256']==digest and bounds['exact_arithmetic']
    extra.update(adverse_sign_directions=box.get('stress_count'),failed_sign_directions=box.get('failed'),
        mechanical_bounds_proved=bounds.get('mechanical_proved'),
        paraxial_bounds_proved=bounds.get('first_order_optics_proved'))
    for n in (256,512):
        score=None
        for k in ('x4direct','x4robustness'):
            file=Path('runs/'+k+'_cudacheck.json')
            if not file.exists():continue
            document=json.loads(file.read_text())
            for row in document['records']:
                if row['key']!=key or row['N']!=n or not row['nominal']:continue
                assert document['sha256'][key]==digest
                score=row['nominal']['score']
                assert abs(score-(report['score']if n==256 else dense_score))<1.e-9
        extra['cuda_fp64_'+str(n)]=score
    return dict(key=key,submission=str(name),sha256=digest,score=report['score'],sign='lower',
      public_reference=.0038578179,relative_reduction_pct=100.*(1.-report['score']/.0038578179),interfaces=len(report['prescription']['surfaces']),
      grey_elements='+'.join(map(str,grey)),minimum_bulk_power=abu,minimum_uncoated_estimate=flux['minimum_uncoated'],
      max_rms_um_121=rays['maximum_rms_um'],min_mtf20_61=angles.get('worst_mtf_20'),mse20_61=angles.get('mean_squared_deficit',[None,None])[1],
      cap_max=geometry['cap'],minimum_separation_um=1000.*geometry['min_separation'],minimum_clearance_um=1000.*rim['min_clearance_mm'],
      EFL_mm=geometry['E'],F_number=geometry['F'],BFD_mm=geometry['bfd'],track_mm=geometry['ttl'],
      minimum_refracted_cosine=reverse['min_cos_transmitted'],max_transverse_n=q.get('peak',{}).get('max_q'),
      independent_score=audit['autocorrelation'],max_mtf_error=max(audit['max_mtf_difference'],audit['max_mtf_difference_dense']),
      independent_512=dense_score,official_components_512=dense_ref,larger_grid_score=max(report['score'],dense_score),
      both_under_00295=max(report['score'],dense_score)<.00295,
      green_elements='+'.join(map(str,green)),minimum_F=channel[0],minimum_d=channel[1],minimum_C=channel[2],**extra)
def main(keys):
    rows=sorted([collect(k)for k in keys],key=lambda t:t['score'])
    p=Path('runs/x4_spherical_confirmations.csv')
    with p.open('w',newline='')as stream:
        out=csv.DictWriter(stream,fieldnames=list(rows[0]))
        out.writeheader();out.writerows(rows)
    print(p,len(rows),rows[0]['key'],rows[0]['score'],flush=True)
if __name__=='__main__':main(sys.argv[1:])

