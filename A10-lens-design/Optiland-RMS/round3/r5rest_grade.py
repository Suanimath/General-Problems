"""Serialize finalists and launch the pristine evaluator in a fresh process.

This pass is independent of the optimizer and follows selection, never feeds back.
"""
from pathlib import Path
import os,sys,subprocess,runpy,tempfile,hashlib,time,json
import numpy as np
from r5rest_trace import qc,beam,config,OUT
from r5rest_link import common
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture
from optiland.fileio import save_optiland_file
from prescription import catalog_material,WAVELENGTHS_UM
from examples.make_optiland_exports import _relative_glass_paths
from optiland_import import prescription_from_optiland,AUTO_CLEAR_MARGIN

def export(state,slot,folder):
    x=np.array(state['x']);I=np.array(state['I']);mask=state['mask']
    assert len(I)==6 and np.isin(I,qc.catalogue).all()
    assert np.max(abs(x[25:]-qc.h[I].ravel()))<1e-10
    f=beam(mask,14,slot)
    assert f(x,1,7) is not None
    s=f.S.copy()
    lens=Optic(name='RESTORE adaptation '+folder.name)
    lens.surfaces.add(index=0,thickness=float('inf'))
    address=1
    for i in range(12):
        if i%2 and mask&(1<<(i//2)):
            assert s[i]==s[i+1] and s[12+i]==0. and i!=slot-6
            continue
        cat,key=qc.names[I[i//2]].split(':',1)
        material='air' if i%2 else catalog_material(dict(name=key,catalog=cat))
        kwargs=dict(aperture=RadialAperture(r_max=s[42])) if i==slot-6 else {}
        lens.surfaces.add(index=address,radius=1./s[i] if s[i] else float('inf'),
                          thickness=s[12+i],material=material,is_stop=(i==slot-6),**kwargs)
        address+=1
    lens.surfaces.add(index=address,thickness=0.)
    lens.set_aperture(aperture_type='float_by_stop_size',value=2*s[42])
    lens.fields.set_type('angle')
    for t in (0,7,10,12,14):lens.fields.add(y=t,x=0.,vx=0.,vy=0.,weight=.2)
    for w in WAVELENGTHS_UM:lens.wavelengths.add(value=w,is_primary=w==.5875618,weight=1/3)
    path=folder/'lens.optiland.json'
    def write():
        save_optiland_file(lens,str(path))
        obj=qc.read(path)
        _relative_glass_paths(obj)
        qc.save(path,obj)
        return obj
    trial,_=prescription_from_optiland(write(),[0,7,10,12,14],1.,WAVELENGTHS_UM)
    for j,surf in enumerate(trial['surfaces']):
        if j!=trial['stop_surface']:
            fp=surf['clear_radius_mm']/(1.+AUTO_CLEAR_MARGIN)
            clear=fp*config['rim_scale']+config['rim_extra']
            assert clear>fp
            lens.surfaces[j+1].aperture=RadialAperture(r_max=clear)
    write()
    return path

def grade(label,state,slot):
    root=OUT/'graded'/label;root.mkdir(parents=True,exist_ok=True)
    out=root/'report.json'
    check=root/'audit.json'
    cli=(Path(os.environ['RELEASE'])/'challenge_evaluator.py').resolve()
    rev=subprocess.check_output(['git','-C',str(cli.parent),'rev-parse','HEAD'],text=True).strip()
    assert rev=='7edc3fcfa29b8baab002d2a647a8ab275b66bb17'
    assert not subprocess.check_output(['git','-C',str(cli.parent),'status','--porcelain','--untracked-files=no'])
    compare=runpy.run_path('../../Optiland-Results/verify.py')['compare']
    source=dict(slot=slot,state=state)
    if (root/'input.json').exists():assert qc.read(root/'input.json')==source
    else:qc.save(root/'input.json',source)
    if check.exists():
        row=qc.read(check)
        assert row['report_sha256']==qc.sha(out) and row['lens_sha256']==qc.sha(root/'lens.optiland.json')
        return row
    t=time.monotonic()
    path=export(state,slot,root)
    with tempfile.TemporaryDirectory(dir=root.resolve()) as tmp:
        p=subprocess.run([sys.executable,str(cli),str(path.resolve()),'--challenge','rms',
            '--output',str(out.resolve())],cwd=tmp,capture_output=True,text=True)
        (root/'cli.log').write_text(p.stdout+p.stderr)
    record=qc.read(out)
    meta=dict(label=label,version=rev,CLI_sha256=qc.sha(cli),lens_sha256=qc.sha(path),report_sha256=qc.sha(out),
              exit=p.returncode,official=record['official'],eligible=record['eligible'],elapsed_s=time.monotonic()-t)
    if record['eligible'] and record['official']:
        actual,n,h=compare('rms',path.read_bytes(),out.read_bytes())
        rows=[common(record,nr,nt) for nr,nt in ((16,64),(32,128))]
        assert all(abs(r['S_fixed']-actual)<5.e-11 for r in rows)
        assert p.returncode==0
        meta.update(score=actual,validation_rays=n,independent=rows)
    else:
        meta.update(violations=record.get('violations'))
    qc.save(check,meta)
    print(label,meta.get('score'),meta.get('eligible'),meta.get('elapsed_s'),flush=True)
    return meta

def finalists(tag,method='all'):
    found={}
    for p in sorted((OUT/tag).glob('*.json')):
        if p.stem in ('summary','precommit'):continue
        q=qc.read(p)
        if 'config' in q:
            label=q['config']['method']
            items=q['completed']
            slot=11
        else:
            label=q['mode']
            items=q['valid']
            slot=q['slot']
        if method!='all' and label not in method.split(','):continue
        for row in items:
            if row['min_slack_mm']<-5e-7 or row['distortion_penalty']>0.:continue
            if label not in found or row['rms_um']<found[label][0]['rms_um']:
                found[label]=(row,slot)
    data=[grade(tag+'_'+label,*pair) for label,pair in sorted(found.items())]
    qc.save(OUT/('grade_'+tag+'_'+method+'.json'),data)
if __name__=='__main__':finalists(*sys.argv[1:])
