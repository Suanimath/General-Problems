"""Entry point for a named in-memory optics experiment, GPUQ only."""
import os,sys,traceback,time,hashlib
from pathlib import Path
from optics_lab.cli import Inputs,DIR,_publish,_sources,parser,run
from o6host import ident,pulse,cp
from optics_lab.optics import FLAGS

ROOT=DIR['wide'].parent
MODELS={'wide':'w6blank2','rms':'f4n5','doublet':'d5_bestApex'}
LENSES={k:str(DIR[k]/'models'/(v+'.optiland.json')) for k,v in MODELS.items()}
REF=str(DIR['wide']/'runs/w6audit_blank2_disk.json')
def source_snapshot():
    files=_sources()
    paths=[ROOT/'o6gate.py',ROOT/'o6submit.sh',ROOT/'o6disp.cuh',DIR['doublet']/'guard.py',
           DIR['doublet']/'d4_solver.cu',DIR['doublet']/'d4_native.cpp']
    for task,prefix in (('wide','w6'),('doublet','d6gpu'),('rms','r6gpu')):
        paths.extend(p for p in DIR[task].glob(prefix+'*') if p.suffix in ('.py','.cu','.cuh'))
    for path in paths:
        files[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    return files
def save(name,result):
    _publish(Path('runs')/(name+'.json'),result)
    print('saved',name,flush=True)

def initial(src):
    tasks=[
        ('bound',['budget',REF]),
        ('wide_response',['response','wide',LENSES['wide']]),
        ('mechanical',['clearance','wide',LENSES['wide']]),
        ('rms',['levers','rms',LENSES['rms']]),
        ('doublet',['levers','doublet',LENSES['doublet']]),
        ('joint',['swap2','wide',LENSES['wide'],'--slots','4','5','--compensate','--keep','8','--replay','2']),
    ]
    errors=[]
    for name,args in tasks:
        try:
            obj=run(parser(batch=True).parse_args(args),src)
            save(name,obj)
            if name=='bound':print('bracket',obj['lower_worst_grid'],obj['upper_worst_grid'],flush=True)
            if name in ('rms','doublet'):
                print(name,[(obj[g]['rays']['failures'],(obj[g]['fixed_sensor'] or {}).get('fixed_sensor_proxy')) for g in ('grid16x64','grid32x128')],flush=True)
            if name=='joint':print('joint',obj['reasons'],flush=True)
        except Exception as e:
            traceback.print_exc()
            errors.append(name)
        pulse(True)
    return dict(errors=errors)
def main():
    if os.getenv('O6_STAGE')!='optics_ram' or Path.cwd().name!='optics-lab-'+os.environ['GPUQ_JOB_ID']:
        raise ValueError('requires private GPUQ stage')
    src=Inputs()
    cmd=sys.argv[1]
    metadata=dict(job=os.environ['GPUQ_JOB_ID'],command=cmd,device=ident(),official=False,
                  models=MODELS,utc_start=time.time(),precision='FP64',lab_flags=FLAGS,
                  duty=os.environ['RMS_DUTY'],tf32_override=os.environ['NVIDIA_TF32_OVERRIDE'])
    print('start',metadata,flush=True)
    metadata['source_snapshot']=source_snapshot()
    try:
        if cmd=='initial':result=initial(src)
        else:
            from optics_lab.experiments import execute
            result=execute(cmd,src,save)
        metadata.update(result=result,completed=not (isinstance(result,dict) and result.get('errors')))
    finally:
        pulse(True)
        final=source_snapshot()
        metadata['changed_sources']=[k for k,h in metadata['source_snapshot'].items() if final.get(k)!=h]
        metadata.update(inputs=src.files,utc_end=time.time())
        save('metadata',metadata)
    if not metadata['completed']:raise SystemExit('incomplete diagnostics, see metadata')
if __name__=='__main__':main()
