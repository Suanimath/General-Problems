"""RAM-only dispatch of optics_lab jobs. No export, scheduling or optical arithmetic."""
import os, re, sys, shutil
from pathlib import Path


def stage(guard):
    folder=Path(__file__).resolve().parent
    home=folder.parent/'Optiland-WideAngle'
    job=os.environ['GPUQ_JOB_ID']
    if not re.fullmatch('[0-9]+',job) or Path.cwd().resolve()!=home:
        raise ValueError('unexpected job or cwd')
    if (Path(sys.argv[2]).resolve()!=folder/'labrun.py' or len(sys.argv)!=4
            or not re.fullmatch('w6[a-zA-Z0-9_]{1,55}',sys.argv[1])
            or not re.fullmatch('[a-zA-Z0-9_]{1,45}',sys.argv[3])):
        raise ValueError('expected a named optics_lab experiment only')
    if (os.getenv('O6_SLICED')!='1' or os.getenv('O6_BURST')!='1'
        or not .01<=float(os.getenv('RMS_DUTY','1'))<=.08
        or int(os.environ['GPUQ_VRAM_MIB'])>2048
        or int(os.environ.get('CUDA_MPS_ACTIVE_THREAD_PERCENTAGE','100'))>20):
        raise ValueError('require <=2 GiB, 20% SM, 8% duty')
    runtime=Path('/run/user')/str(os.getuid())
    if runtime.stat().st_uid!=os.getuid() or runtime.stat().st_dev==home.stat().st_dev:
        raise ValueError('requires separate private runtime')
    if shutil.disk_usage(runtime).free<320*2**20:raise SystemExit('tmpfs space')
    work=runtime/('optics-lab-'+job)
    work.mkdir(mode=0o700)
    for k in ('runs','tmp','models'):(work/k).mkdir()
    for key in ('glass.json','excluded.json','runs/bulk_power.json'):
        (work/key).symlink_to(home/key)
    os.environ.update(RMS_SAFE_DIR=str(home),CUPY_CACHE_IN_MEMORY='1',
            CUPY_CACHE_DIR=str(work/'tmp/cupy'),CUDA_CACHE_DISABLE='1',
            TMPDIR=str(work/'tmp'),XDG_CACHE_HOME=str(work/'tmp'))
    sys.argv[2]=str(folder/'labrun.py')
    os.chdir(work)
    print('Private RAM job',work,flush=True)
    guard.supervise(small_lease=True,worker_read_limit=4*1024**3,small_spool=home,ram_only=True)
