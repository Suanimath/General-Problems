"""A small, one-use tmpfs stage for GPUQ optics jobs.

Read inputs from their existing directories. Only dispatch, monitoring and
bounded results I/O live here. No solver or data reduction on the host.
"""
import os, re, sys, tempfile, shutil
from pathlib import Path

ALLOWED={
 'Optiland-WideAngle':('w6rail.py','w6fit.py','w6arc.py','w6iso.py','w6reflow.py','w6lock.py'),
 'Optiland-RMS/round3':('r6tree.py','r6plane.py','r6lock.py'),
 'Optiland-Doublet':('d6quartic.py','d6restart.py','d6project.py','d6rank.py','d6jet.py','d6scout.py')
}
MiB=1<<20
def archive(stage,destination):
    files=[p for p in (stage/'runs').iterdir() if not p.is_symlink()]
    if any(not p.is_file() or not re.fullmatch('[wrd]6[a-zA-Z0-9_.-]+',p.name) for p in files):
        raise ValueError('unexpected output')
    total=sum(p.stat().st_size for p in files)
    if total>6*MiB or shutil.disk_usage(destination).free<2560*MiB+total:
        raise SystemExit('bounded export deferred')
    for p in files:
        if (destination/'runs'/p.name).exists():raise FileExistsError(p.name)
    for p in files:
        out=destination/'runs'/p.name
        tmp=out.with_name('.'+out.name+'.gpuq'+os.environ['GPUQ_JOB_ID'])
        with p.open('rb') as src,tmp.open('xb') as dst:
            shutil.copyfileobj(src,dst)
            dst.flush();os.fsync(dst.fileno())
        if tmp.stat().st_size!=p.stat().st_size:raise IOError('truncated output')
        os.link(tmp,out)
        tmp.unlink()
    print('spooled',total,'bytes',[p.name for p in files],flush=True)

def stage(guard):
    here=Path.cwd().resolve()
    project=Path(__file__).resolve().parent
    rel=here.relative_to(project).as_posix()
    tag=sys.argv[1];cmd=sys.argv[2]
    if not re.fullmatch('[rwd]6[a-zA-Z0-9_]{1,60}',tag) or cmd not in ALLOWED.get(rel,()):
        raise ValueError('not a bounded GPU experiment')
    if (os.getenv('O6_SLICED')!='1' or os.getenv('O6_BURST')!='1'
            or float(os.getenv('RMS_DUTY','1'))>.08 or int(os.environ['GPUQ_VRAM_MIB'])>2048
            or int(os.getenv('CUDA_MPS_ACTIVE_THREAD_PERCENTAGE','100'))>20):
        raise ValueError('8% duty, <=20% SM and <=2 GiB of device memory required')
    if (here/'runs'/(tag+'.csv')).exists():raise FileExistsError(tag)
    if '--out' in sys.argv:
        out=sys.argv[sys.argv.index('--out')+1]
        if not re.fullmatch('runs/[rwd]6[a-zA-Z0-9_]+[.]json',out):raise ValueError('output path')
    runtime=Path('/run/user')/str(os.getuid())
    if runtime.stat().st_uid!=os.getuid() or runtime.stat().st_dev==here.stat().st_dev:
        raise SystemExit('private runtime filesystem unavailable')
    if shutil.disk_usage(runtime).free<320*MiB or shutil.disk_usage(here).free<2560*MiB:
        raise SystemExit('insufficient space to stage')
    root=Path(tempfile.mkdtemp(dir=runtime,prefix='o6-'+tag+'-'))
    print('memory workspace',root,flush=True)
    work=root/rel
    work.mkdir(parents=True)
    (work/'runs').mkdir()
    (work/'tmp').mkdir()
    for f in project.glob('o6*.cuh'):(root/f.name).symlink_to(f)
    for f in here.iterdir():
        if f.suffix in ('.cpp','.cu','.cuh','.h','.hpp','.py') or f.name in ('glass.json','excluded.json','models'):
            (work/f.name).symlink_to(f)
    for f in (here/'runs').iterdir():
        if f.suffix not in ('.json','.partial'):continue
        if f.name.startswith(('w5_','w6','r6','d6gpu_')) or f.name in ('bulk_power.json','q4_catalog.json','r2_qualify.json'):
            (work/'runs'/f.name).symlink_to(f)
    os.environ.update(TMPDIR=str(work/'tmp'),CUPY_CACHE_IN_MEMORY='1',
                      CUPY_CACHE_DIR=str(work/'tmp'/'cupy'),CUDA_CACHE_DISABLE='1',
                      RMS_SAFE_DIR=str(here))
    sys.argv[2]=str(here/cmd)
    os.chdir(work)
    try:
        guard.supervise(small_lease=True,worker_read_limit=4*1024**3,small_spool=here)
    finally:
        os.chdir(here)
        # On export failure retain the checkpoint in the private stage.
        archive(work,here)
        shutil.rmtree(root)

