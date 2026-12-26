"""Single, finite foreground LDG-EA replication. No writes to upstream.
Use an external working directory, LDG, LDGPY, PYTHONPATH and one CPU per worker.
For the five official seeds use 20260415 through 20260419 individually.
"""
from argparse import ArgumentParser
from pathlib import Path
import os,sys,subprocess,json,hashlib
from base_dg import ROOT,UPSTREAM,require,save
from exec_ldg import supervise

def cli(mode,seed,workers):
    if mode not in ('smoke','pair','full'):raise ValueError(mode)
    lam,cap,total={'smoke':(1,4,4),'pair':(2,2048,8192),'full':(25,100000,25000000)}[mode]
    require(1<=workers<=lam,'worker count')
    a=['--lens-topology','double-gauss','--evaluation-threads','1','--seed',str(seed),'--mu','1',
       '--alpha','0.741148625264','--max-regenerations','1000','--bipop-target-tol-fun','1e-5',
       '--bipop-tolfun','1e-11','--bipop-tolx','1e-11','--bipop-archive-epsilon','0.001',
       '--bipop-round-decimals','12','--post-optimization-max-gradient-evals','50',
       '--lbfgsb-ftol','1e-7','--lbfgsb-gtol','1e-5','--lambda',str(lam),'--descriptor-workers',str(workers),
       '--max-evals',str(total),'--bipop-max-evals-per-descriptor',str(cap),
       '--bipop-max-restarts','1' if mode=='smoke' else '9']
    return a+(['--bipop-sigma0','0.1','--disable-post-optimization'] if mode=='smoke' else [])
def precheck(upstream,exe):
    rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=upstream,text=True).strip()
    require(rev==UPSTREAM,'source pin')
    require(subprocess.run(['git','diff','--quiet','HEAD','--','examples','lensgopt','requirements.txt'],
              cwd=upstream).returncode==0,'upstream modified')
    pins=(upstream/'requirements.txt').read_text().splitlines()
    pairs={k:v for k,v in (line.split('==')for line in pins if '==' in line)}
    req=list(pairs)+['jaxlib','scipy','psutil']
    out=json.loads(subprocess.check_output([exe,'-c',
         f'import importlib.metadata as m,json;print(json.dumps({{k:m.version(k) for k in {req!r}}}))'],text=True))
    require(all(out[k]==v for k,v in pairs.items()),'dependency pins')
    return out
def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('dest',type=Path)
    p.add_argument('--mode',choices=('smoke','pair','full'),required=True)
    p.add_argument('--seed',type=int,default=20260415)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--prior',type=Path,nargs='+')
    p.add_argument('--cache',type=Path)
    p.add_argument('--check-only',action='store_true')
    a=p.parse_args()
    src=Path(os.environ['LDG']).resolve()
    exe=os.environ['LDGPY']
    dest=a.dest.resolve()
    require(not dest.exists(),'use a new output directory')
    opts=cli(a.mode,a.seed,a.workers)
    script=src/'examples/ldg-ea-application/run_lens_ldgea_experiment.py'
    env=dict(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_PLATFORM_NAME='cpu',JAX_ENABLE_X64='1',
          XLA_FLAGS='--xla_cpu_multi_thread_eigen=false --xla_force_host_platform_device_count=1',
          OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1',
          TF_NUM_INTEROP_THREADS='1',TF_NUM_INTRAOP_THREADS='1',LENS_LDGEA_EVALUATION_THREADS='1',
          LENS_LDGEA_WORKER_SPAWN_STAGGER_SECONDS='1',JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS='0.3')
    paths=[str(ROOT),str(ROOT.parent/'cooke'),str(src)]
    os.environ.update(env,PYTHONPATH=os.pathsep.join(paths))
    if a.prior:
        script=ROOT/'resume_ldg.py'
        os.environ['LDG_PRIOR']=os.pathsep.join(str(t.resolve()) for t in a.prior)
    if a.cache:os.environ['JAX_COMPILATION_CACHE_DIR']=str(a.cache.resolve())
    cpus=sorted(os.sched_getaffinity(0))
    require(len(cpus)>=a.workers,'at least one allowed CPU per worker')
    info=dict(upstream=UPSTREAM,options=opts,env=env,versions=precheck(src,exe),cpus=cpus,
              resumed=bool(a.prior),cache=bool(a.cache),entry=script.name)
    if a.check_only:
        print(json.dumps(info));return 0
    dest.mkdir(parents=True)
    save(dest/'launch.json',info)
    return supervise(dest,[exe,'-u',str(script),'--output-dir',str(dest),*opts])
if __name__=='__main__':sys.exit(main())

