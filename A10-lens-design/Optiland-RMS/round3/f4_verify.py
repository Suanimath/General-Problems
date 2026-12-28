"""Rerun the pinned CLI then trace an independent azimuthally shifted bundle."""
from pathlib import Path
from hashlib import sha256
import json, subprocess, sys, os, tempfile, runpy, ctypes as ct
import numpy as np
import physical_check as pc
def digest(f):return sha256(f.read_bytes()).hexdigest()

def build():
    out = Path('runs/f4libphysical.so')
    subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared','-fno-math-errno',
                    'physical_check.cpp','-o',str(out)],check=True)
    lib=ct.CDLL(str(out))
    lib.shoot.argtypes=[ct.c_int]*3+[ct.c_double]*2+[ct.c_void_p]*3
    pc.build=lambda:lib
    return lib

def verify(key):
    assert key.startswith('f4')
    lens=Path('models/'+key+'.optiland.json')
    report=Path('models/'+key+'.report.json')
    cli=Path(os.environ['RELEASE']).resolve()/'challenge_evaluator.py'
    compare=runpy.run_path('../../Optiland-Results/verify.py')['compare']
    with tempfile.TemporaryDirectory() as tmp:
        target=Path(tmp)/'score.json'
        subprocess.run([sys.executable,str(cli),str(lens.resolve()),'--challenge','rms',
                        '--output',str(target)],check=True,cwd=tmp,stdout=subprocess.PIPE)
        data=target.read_bytes()
    official,count,h=compare('rms',lens.read_bytes(),data)
    assert json.loads(data)==json.loads(report.read_bytes())
    p=pc.Prescription(key);sur=p.f
    print(key,h,official,count,'matched',flush=True)
    con={t['name']:t['value'] for t in p.data['constraints']}
    assert con['EFL_mm']>=49.5 and con['F_number']<=4.08 and con['total_track_mm']<=80
    assert con['BFD_mm']>=10 and con['minimum_edge_thickness_mm']>=1 and con['minimum_center_thickness_mm']>=2
    exact=np.array([1000*f['rms_mm'] for f in p.data['field_metrics']])
    scores=[]
    for nr,nt in [(16,64),(32,128)]:
        vals=np.array([p.image(sur,t,nr,nt) for t in p.angles])
        mse=float(np.mean((vals[:,0]/25)**2))
        shift=float(np.max(abs(vals[:,0]-exact)))
        rec=dict(rings=nr,azimuths=nt,shift_fraction=.351,rms_um=vals[:,0].tolist(),
                 score=mse,abs_score_error=abs(mse-official),max_rms_difference_um=shift)
        assert rec['abs_score_error']<5.e-13 and shift<1.e-8
        scores.append(rec)
        print('independent',rec,flush=True)
    # Follow the physical pupil out to exactly 1.0. The stop has zero margin at its rim by construction.
    assert sur[p.l,5]>=p.a-2.e-9
    s=sur.copy();s[p.l,5]=np.inf
    n=1440
    angles=np.linspace(0.,14.,141)
    theta=np.arange(n)*(2*np.pi/n);xy=np.column_stack([np.cos(theta),np.sin(theta)])
    out=np.empty((3,n,4));rows=[]
    for deg in angles:
        assert pc.build().shoot(len(s),p.l,n,np.deg2rad(deg),p.a,
                                s.ctypes.data,xy.ctypes.data,out.ctypes.data)==0
        rows.append([float(deg),*np.min(out[:,:,2],axis=1).tolist(),float(np.max(out[:,:,3]))])
    mat=np.array(rows)
    np.savetxt('runs/'+key+'_rim.csv',mat,header='field_deg,F_mm,d_mm,C_mm,aim_error_mm',delimiter=',',comments='')
    rim=dict(angles=len(angles),azimuths=n,wavelengths=3,rays=len(rows)*n*3,
             min_nonstop_mm=float(mat[:,1:-1].min()),max_stop_miss_mm=float(mat[:,-1].max()))
    gap=p.check(sur)
    assert rim['min_nonstop_mm']>0 and rim['max_stop_miss_mm']<1.e-9 and gap>=-1.e-13
    result=dict(key=key,file=h,cli=digest(cli),report=digest(report),score=official,validation_rays=count,
                same_report=True,independent=scores,full_rim=rim,minimum_separation_mm=gap,constraints=con)
    Path('runs/'+key+'_verified.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(key,rim,gap,flush=True)
if __name__=='__main__':
    build()
    for label in sys.argv[1:]:verify(label)
