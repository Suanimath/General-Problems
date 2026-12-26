"""Account a complete CPU branch, with a cold JAX score and C++ build costs.

Call this script in the solver environment, with LDGPY and LDG set as for
ldg_cli.py. A build timing record can be shared across runs on the same host.
Charge its full cost to every branch. No search is run in --build-only mode.
"""
from time import perf_counter
WALL0=perf_counter()
import os,json,tempfile,sys,subprocess,hashlib,resource,platform,shlex
from pathlib import Path
from argparse import ArgumentParser
from importlib.metadata import version
from base_dg import Guard,require,read,save,ROOT,DATA
import re

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def combined():
    q=[resource.getrusage(k)for k in (resource.RUSAGE_CHILDREN,resource.RUSAGE_SELF)]
    return sum(u.ru_utime+u.ru_stime for u in q)
def output(cmd):
    return subprocess.check_output(cmd,cwd=ROOT,text=True).strip()
def native():
    keys=['build.sh','bundle.cpp','aimed_rim.hpp','catalog_tree.cpp','../joint_design/rays.cpp']
    paths=keys+['libdg.so','libbundle.so','libcatalog.so']
    return {f:sha(ROOT/f)for f in paths}
def compile_record(folder):
    require(not folder.exists(),'new build log directory required')
    guard=Guard(folder)
    t=perf_counter();s=combined()
    cmds=[];out=native()
    with tempfile.TemporaryDirectory()as dst:
        for cmd in (ROOT/'build.sh').read_text().splitlines():
            if not cmd.startswith('${CXX:-g++}'):continue
            a=shlex.split(cmd.replace('${CXX:-g++}',os.getenv('CXX','g++')))
            target=a[-1]
            if target not in out:continue
            dest=Path(dst)/target
            guard.tick(0,1,True)
            subprocess.run(a[:-1]+[str(dest)],cwd=ROOT,check=True)
            require(sha(dest)==out[target],'stale library '+target)
            cmds.append(a)
    require(len(cmds)==3,'all training libraries')
    record=dict(commands=cmds,hashes=out,compiler=output([os.getenv('CXX','g++'),'--version']).splitlines()[0],
               cpu=combined()-s,wall=perf_counter()-t)
    save(folder/'build.json',record)
    print('native build',record['cpu'],record['wall'])
def revision():
    sources=sorted(list(ROOT.glob('*.py'))+list(ROOT.glob('*.hpp'))+list(ROOT.glob('*.cpp')))
    core=['../cooke/common.py','../joint_design/boxls.py','../joint_design/rays.cpp','build.sh',
          'data/LD01m/catalog.json','data/DG08/order_4.json','data/DG08/order_5.json','data/DG08/order_7.json']
    h={s.name:sha(s)for s in sources}
    for f in core:
        if (ROOT/f).is_file():h[f]=sha(ROOT/f)
    return h
def run(args):
    out=DATA/args.out
    require(not out.exists(),'new run directory required')
    prefix=DATA/args.prefix
    limits=read(prefix/'limits.json')
    seed=read(prefix/'first.json')['seed']
    build=read(DATA/args.build/'build.json')
    require(build['hashes']==native(),'binary or source changed')
    saved=revision()
    meta=dict(git=output(['git','rev-parse','HEAD']),source=saved,build_record=args.build,
           python=platform.python_version(),packages={k:version(k)for k in ('numpy','scipy','quadprog','psutil')},
           cpus=sorted(os.sched_getaffinity(0)),method=args.method,cap=args.cap,seed=seed,prefix=args.prefix,
           openblas=os.environ.get('OPENBLAS_NUM_THREADS'))
    require(len(meta['cpus'])==1 and meta['openblas']=='1','single CPU BLAS')
    cmd=[sys.executable,'-u',str(ROOT/'joint_ldg.py'),args.out,args.prefix,'--method',args.method]
    if args.cap is not None:cmd.extend(['--cap',str(args.cap)])
    if args.development:cmd.append('--debug-no-replay')
    require((not args.development and args.cap is None) or seed==20260415,'debugging only on development seed')
    if seed!=20260415:
        frozen=read(ROOT/'freeze.json')
        require(args.method in frozen['methods'] and all(saved[k]==v for k,v in frozen['solver'].items()),
                'method not frozen')
    p=subprocess.run(cmd,cwd=ROOT)
    meta.update(returncode=p.returncode,cold_author=not args.development,
             build_cpu=build['cpu'],build_wall=build['wall'],wall=perf_counter()-WALL0,cpu=combined())
    # Padding covers wrapper import, timing granularity and the final write.
    meta.update(wall_upper=meta['wall']+build['wall']+2.,cpu_upper=meta['cpu']+build['cpu']+2.)
    meta['valid']=bool(not args.development and p.returncode==0 and meta['wall_upper']<=limits['wall_cap'] and
               meta['cpu_upper']<=limits['cpu_cap'])
    save(out/'run.json',meta)
    print('usage',meta['returncode'],meta['cpu_upper'],meta['wall_upper'],meta['valid'])
    return p.returncode
def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('out');p.add_argument('prefix',nargs='?')
    p.add_argument('--build-only',action='store_true')
    p.add_argument('--build',default='LD01m')
    p.add_argument('--method',default='left')
    p.add_argument('--cap',type=int)
    p.add_argument('--development',action='store_true')
    a=p.parse_args()
    require(all(re.fullmatch(r'[a-zA-Z0-9_-]+',s)for s in (a.out,a.prefix or 'none',a.build)),'output path')
    require(len(os.sched_getaffinity(0))==1,'single search core')
    if a.build_only:
        compile_record(DATA/a.out)
        return 0
    require(a.prefix is not None,'need prefix')
    return run(a)
if __name__=='__main__':sys.exit(main())

