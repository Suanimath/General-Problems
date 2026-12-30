"""Sequential CUDA workers under the same guard and GPUQ ID. I/O only.
The initial torch process is replaced, so torch and cupy never own simultaneous
CUDA contexts. Never submit from inside the job. A failed arm cannot be
silently counted as a win. Read the stage ledger alongside the optical reports.
"""
import json,os,runpy,sys,time,traceback
from pathlib import Path

root=Path(__file__).resolve().parent.parent
w=root/'Optiland-WideAngle'
r=root/'Optiland-RMS'/'round3'
d=root/'Optiland-Doublet'

def handoff(path):
    if not os.getenv('GPUQ_JOB_ID') or os.environ.get('DEVICE_RMS')!='gpu':
        raise RuntimeError('guarded GPUQ allocation required')
    env=os.environ.copy()
    base=env.get('H7_CUPY_ENV')
    venv=Path(base) if base else next(p/'env' for p in Path('/tmp').glob('gp-cfd.*')
                                     if (p/'env/bin/python').is_file() and p.stat().st_uid==os.getuid())
    nv=next((venv/'lib').glob('python*/site-packages/nvidia'))
    py=venv/'bin/python'
    env.update(CUDA_PATH=str(nv/'cuda_runtime'),PYTHONPATH=str(root),
               LD_LIBRARY_PATH=':'.join([str(nv/k/'lib') for k in
                   ('cuda_runtime','cuda_nvrtc','nvjitlink','cufft')]+[env.get('LD_LIBRARY_PATH','')]))
    print('transition to CuPy GPUQ',env['GPUQ_JOB_ID'],py,flush=True)
    os.execve(py,[str(py),'-Bu',str(Path(__file__).resolve()),str(path.resolve())],env)

def run(prior):
    if not os.environ.get('GPUQ_JOB_ID') or os.environ.get('DEVICE_RMS')!='gpu':
        raise RuntimeError('GPUQ required')
    import o6host as host
    from H7 import evidence
    data=json.loads(prior.read_bytes())
    if not data['tasks']:raise ValueError('missing prior stage')
    tag='h7j'+os.environ['GPUQ_JOB_ID']
    name=w/'runs'/('w6'+tag+'.ledger.json')
    ledger=dict(official=False,prior=str(prior),device=host.ident(),stages=[],finished=False,
                prior_errors=data.get('errors',{}))
    if name.exists():raise FileExistsError(name)
    def save():
        tmp=name.with_suffix('.tmp')
        tmp.write_text(json.dumps(ledger,allow_nan=False,indent=1)+'\n')
        tmp.replace(name)
    def stage(path,script,*args):
        if any((location/'STOP').exists() for location in (root,w,r,d)):raise SystemExit('STOP')
        os.chdir(path)
        sys.path.insert(0,str(path))
        sys.argv=[script,*map(str,args)]
        row=dict(subdir=path.relative_to(root).as_posix(),argv=sys.argv[:],started=time.time(),status='running')
        ledger['stages'].append(row);save()
        print('stage',row,flush=True)
        try:
            runpy.run_path(str(path/script),run_name='__main__')
            host.pulse()
            row.update(status='completed')
        except (Exception,SystemExit) as e:
            row.update(status='error',error=str(e))
            traceback.print_exc()
        finally:
            row.update(ended=time.time());save()
            sys.path.pop(0)
            host.cp.get_default_memory_pool().free_all_blocks()
        return row['status']=='completed'
    wp='w6'+tag
    domain='runs/'+wp+'domain.json'
    fit='runs/'+wp+'fit.json'
    ref='runs/'+wp+'blank2.disk.json'
    stage(w,'w6audit.py','models/w6blank2.optiland.json','--dense','--fft-check',
          '--compare','runs/w6audit_blank2_disk.json','-o',ref)
    if 'w' in data['tasks'] and stage(w,'w6h7.py','--prior',prior,'--out',domain):
        stage(w,'w6fit.py','--source',domain,'--out',fit,'--arms','physical','hybrid',
              '--groups','explore','--count','5','--batch','6','--grids','256','--warm','7','--polish','36')
    # Use the same grid, step and geometry budget for both dense refinements.
    for arm in ('hybrid','physical'):
        seed=Path(fit).with_suffix('.'+arm+'.json')
        if not (w/seed).is_file():
            ledger.setdefault('no_seed',[]).append(arm);save();continue
        output='runs/'+wp+arm+'.json'
        stage(w,'w6blank.py','fine','--source',seed,'--out',output,'--steps','5',
              '--grids','256','512','--weight','.85','--check')
        best=Path(output).with_suffix('.best.json')
        src=best if (w/best).is_file() else seed
        lens='models/'+wp+arm+'.optiland.json'
        flags=['--dense','--fft-check','--compare',ref if (w/ref).is_file() else 'runs/w6audit_blank2_disk.json']
        stage(w,'w6audit.py',src,*flags,'--export',lens,'-o','runs/'+wp+arm+'.audit.json')
        if (w/lens).is_file():
            stage(w,'w6audit.py',lens,*flags,'-o','runs/'+wp+arm+'.disk.json')
            stage(w,'w6clear.py',lens,'--out','runs/'+wp+arm+'.edge.json')
    if 'r' in data['tasks']:stage(r,'r6h7.py','--prior',prior,'--out','runs/r6'+tag+'.json')
    if 'd' in data['tasks']:stage(d,'d6h7.py','--prior',prior,'--tag','d6gpu_'+tag)
    for problem,folder,check in [('w',w,evidence.wide),('r',r,evidence.rms),('d',d,evidence.doublet)]:
        os.chdir(folder)
        sys.path.insert(0,str(folder))
        try:
            result=check(tag)
            ledger.setdefault('independent',{})[problem]=result
            print('GPU evidence',problem,result,flush=True)
        except Exception as err:
            ledger.setdefault('audit_errors',{})[problem]=str(err)
            traceback.print_exc()
        finally:
            sys.path.pop(0)
            save()
    ledger['finished']=True
    ledger['all_stages_ok']=(not ledger.get('audit_errors') and not ledger['prior_errors']
                             and all(s['status']=='completed' for s in ledger['stages']))
    save()
    print('ledger',name,flush=True)
    if not ledger['all_stages_ok']:raise SystemExit('inspect stage errors')
if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
