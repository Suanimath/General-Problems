"""Assemble, run and check a compact implementation with anonymous glasses.

Only the F/d/C triplets enter the search as data. Rebuild the ordered
candidate set inside the clean directory. See SPECTRAL_HULL and FINITE_RAY.
"""
import ast,hashlib,json,os,sys,subprocess,tempfile,zipfile,shutil,time,importlib.util
from pathlib import Path
import numpy as np


KERNELS='duty.py model.cpp r3_shell.cpp r3_shell.cu r3_meritpath.cpp r3_dispersion.cpp r3_pivot.cpp r3_pivot.cu r3_dense.cu'.split()


def functions(module,*names):
    # Ship the same arithmetic without diagnostics that import prior designs.
    src=Path(module+'.py').read_text()
    code=src.splitlines()
    tree=ast.parse(src)
    lines=[]
    for name in names:
        f=next(z for z in tree.body if isinstance(z,ast.FunctionDef)and z.name==name)
        k=min(v.lineno for v in [f,*f.decorator_list])
        lines+=code[k-1:f.end_lineno]+['','']
    return '\n'.join(lines)


TOP='''"""Solve the doublet problem from the F/d/C table in indices.npy."""
import sys,hashlib,json,time
from hashlib import sha256
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache
import numpy as np
from scipy.spatial import ConvexHull,Delaunay,QhullError
from scipy.stats import qmc
from duty import pace
Q=F
NC=17
G=np.load('indices.npy',allow_pickle=False)
assert G.ndim==2 and G.shape[1]==3 and G.dtype==np.float64 and (G>1.).all()
names=list(map(str,range(len(G))))
V=(G[:,1]-1.)/(G[:,0]-G[:,2])
S=(G[:,1]-G[:,2])/(G[:,0]-G[:,2])
unique=np.unique(G,axis=0,return_index=True)[1]
assert len(unique)==len(G)
Path('runs').mkdir(exist_ok=True)
def read(path):return json.loads(Path(path).read_text())
'''


RUN='''
def discover(label,side=0,law=0,mode=0,o=5,seed=23567,cap=4096,keep=512):
    assert law in (0,1)and side in (0,1)and 0<=mode<4
    t=time.monotonic()
    P,a,d=generate(side,law,o,mode,seed,12)
    n=d['candidates']
    assert n>=cap>=keep>=32
    which=np.sort(np.random.default_rng(seed+671).choice(n,cap,replace=False))
    a={k:x[which]for k,x in a.items()}
    r=refit(P,a,keep)
    path=Path('runs/'+label+'.npz')
    np.savez_compressed(path,**a)
    d.update(**r,screen_cap=cap,file=sha256(path.read_bytes()).hexdigest(),
             seconds=time.monotonic()-t,device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    path.with_suffix('.json').write_text(json.dumps(d,indent=2)+'\\n')
    print('result',label,d['best_glass'],d['best'],d['seconds'])

if __name__=='__main__':
    discover(sys.argv[1],*map(int,sys.argv[2:]))
'''


def program():
    order=[TOP,functions('project','allpairs'),functions('r3_glass','catalog'),
      functions('r3_support','spectra'),functions('r3_cert','rational_solve'),
      functions('r3_hull','features'),functions('r3_hull_replay','lattice'),
      functions('r3_order','lifetime','run').replace('def run(','def order('),
      "t0=time.monotonic()\norder()\nif sys.argv[1]=='prepare':sys.exit(0)\nimport cupy as cp\n"]
    gpu=Path('gpu.py').read_text()
    t=Path('r3_physical.py').read_text()
    opt=functions('r3_rearfit','opt').replace('    from gpu import cp,grids,mod,merit','')
    actual=functions('r3_dense','kernels','fixed','evaluate').replace('def evaluate(','def full(')
    shell=functions('r3_sweep','source','module','ring','derivatives','update','steps').replace('source()','shell_source()')
    choose=functions('r3_meritpath','choice')
    choose=choose[:choose.index('    elif mode==2:')]+'    elif mode!=0:raise ValueError(mode)\n    return u\n'
    create=functions('r3_pivot_gpu','family','batch','starts','generate').replace('steer.','')
    s=functions('r3_pivot','source').replace('def source():','def optics():')
    src=functions('r3_pivot_gpu','source').replace('steer.source()','optics()')
    order+=[functions('base','grid'),gpu[gpu.index('source=Path'):gpu.index('def optimize(')],
            functions('r3_bend','small'),functions('r3_shell','angles'),shell,actual,opt,
            t[t.index('SCHEDULE='):t.index('FAST=')],functions('r3_physical','full_gpu'),
            functions('r3_mp_gpu','refit'),functions('r3_bridge_gpu','digest'),
            functions('r3_gapwindow','reference'),choose,s,src,create,RUN]
    code='\n\n'.join(order)
    assert not any(word in code for word in ('r3focus','models/','r2edge','K-GFK68','N-KZFS11','r3match6','0.0043'))
    compile(code,'solve.py','exec')
    return code


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def execute(label,mode='prepare',*params):
    from r3_glass import G,unique
    rng=np.random.default_rng(614349)
    u=rng.permutation(unique)
    assert len(u)==len(unique)==1501
    t=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='doublet-empty-') as d:
        root=Path(d)
        for name in KERNELS:shutil.copyfile(name,root/name)
        (root/'solve.py').write_text(program())
        np.save(root/'indices.npy',G[u],allow_pickle=False)
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
        if mode=='prepare':env.pop('PYTHONPATH',None)
        else:
            # A package may be symlinked individually into a common library
            # directory. Resolving its target can hide its sibling modules.
            roots=[Path(importlib.util.find_spec(pkg).origin).absolute().parents[1]
                   for pkg in ('cupy','cupy_backends','fastrlock')]
            env['PYTHONPATH']=os.pathsep.join(dict.fromkeys(map(str,roots)))
        files=sorted(root.iterdir())
        manifest={x.name:digest(x)for x in files}
        assert sorted(manifest)==sorted(KERNELS+['indices.npy','solve.py'])
        args=['prepare']if mode=='prepare'else [label,*params]
        subprocess.run([sys.executable,'-u','solve.py',*args],env=env,cwd=d,check=True)
        elapsed=time.monotonic()-t
        # No reference ranks enter the subprocess. Only after it returns
        # compare its restored ordering and physical glass identities.
        v=np.load(root/'runs/r3ordered.npz')
        q=np.load('runs/r3ordered.npz')
        assert np.array_equal(u[v['pairs']],q['pairs'])and np.array_equal(v['ids'],q['ids'])
        entry=dict(manifest=manifest,ordering=digest(root/'runs/r3ordered.npz'),pairs=len(v['pairs']),
            hash_pairs=hashlib.sha256(G[u[v['pairs']]].tobytes()).hexdigest(),args=args,elapsed=elapsed)
        if mode!='prepare':
            p=root/'runs'/(label+'.npz')
            a=np.load(p)
            k=json.loads(p.with_suffix('.json').read_text())
            assert digest(p)==k['file']
            out=Path('runs')/(label+'.npz')
            def remap():
                for j in a.files:yield j,(u[a[j]].astype(np.int32)if j=='pair'else a[j])
            np.savez_compressed(out,**dict(remap()))
            entry.update(physical_hash=digest(out),metadata=k)
            if mode.startswith('r3pv_'):
                ref=np.load('runs/'+mode+'.npz')
                for j in a.files:
                    assert np.array_equal(ref[j],u[a[j]]if j=='pair'else a[j],equal_nan=True),j
                entry['identical_to']=mode
            zipname=Path('runs')/(label+'_source.zip')
            with zipfile.ZipFile(zipname,'w',zipfile.ZIP_DEFLATED)as bundle:
                for x in files:bundle.write(x,x.name)
            with zipfile.ZipFile(zipname)as z:
                assert not z.testzip()and all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in manifest.items())
            entry['kit']=digest(zipname)
        Path('runs/'+label+'.json').write_text(json.dumps(entry,indent=2)+'\n')
        print('clean',label,elapsed,entry['pairs'],entry.get('identical_to',''))


if __name__=='__main__':execute(*sys.argv[1:])

