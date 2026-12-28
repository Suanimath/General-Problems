"""Checked summary for the locked official score and auxiliary field sweeps."""
import csv,hashlib,json,sys
from pathlib import Path

def read(path):
    return json.loads(Path(path).read_text())

def summarize(key):
    p=read('models/'+key+'.report.json')
    s=read('runs/'+key+'_sweep_256.json')
    q=read('runs/'+key+'_ray_audit.json')
    v=read('runs/'+key+'_audit.json')
    a=read('runs/'+key+'_distortion.json')
    m=read('runs/'+key+'_mount.json')
    digest=hashlib.sha256(Path('models/'+key+'.optiland.json').read_bytes()).hexdigest()
    assert p['official'] and p['eligible'] and p['status']=='eligible' and not p['violations']
    assert p['mtf_convergence']['passed'] and digest==v['sha256']
    assert v['max_mtf_difference']<1.e-8 and v['max_mtf_difference_dense']<1.e-8
    assert q['min_nonstop_clearance_mm']>0. and q['min_ray_path_mm']>0.
    assert q['max_stop_error_mm']<1.e-7
    assert s['count']==241 and s['official_fields_vs_cpp_max_error']<1.e-8
    with open('runs/'+key+'_sweep_256.csv') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==241
    M=[float(row[k]) for row in rows for k in ['tangential','sagittal']]
    assert abs(sum((1.-x)**2 for x in M)/len(M)-s['angle_uniform_loss'])<1.e-10
    chosen=[float(row[k])for row in rows[::80] for k in ['tangential','sagittal']]
    assert len(chosen)==8 and abs(sum((1.-x)**2 for x in chosen)/8-p['score'])<1.e-10
    return dict(key=key,sha256=digest,score=p['score'],mtf_mean_8=sum(chosen)/8,
        dense_fft_max_mtf_change=p['mtf_convergence']['maximum_absolute_change'],
        minimum_plane_mount_space_mm=m['minimum_mm'],maximum_distortion_pct=a['max_absolute_distortion_pct'],
        maximum_distortion_deg=a['extremum_deg'],angular_mean_mtf=s['mean_MTF'],
        uniform_sample_loss=s['angle_uniform_loss'],minimum_tangential_mtf=s['min_T'],
        minimum_sagittal_mtf=s['min_S'],minimum_tangential_angle=s['min_T_angle'],
        nominal_absorption_minimum=q['min_nominal_transmission_absorption_only'],max_rms_um=q['maximum_rms_um'])

if __name__=='__main__':
    labels=sys.argv[1:] or ['pol1','clear1','ring3']
    baseline=read('runs/leaderboard_fresh.json')
    data=[summarize(t) for t in labels]
    for row in data:
        row['loss_reduction_pct_vs_public_leader']=100*(1.-row['score']/baseline['scores'][0])
    with open('runs/'+'_'.join(labels)+'_comparison.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader();w.writerows(data)
    for d in data:print(d['key'],d['score'],d['uniform_sample_loss'],d['loss_reduction_pct_vs_public_leader'])
