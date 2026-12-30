"""Counters on the existing true-stop, full 3-colour bond tracer, one CPU core.

The CUDA-derived CPU optics and mask logic from p4_bond remain unchanged.
The counters distinguish ray starts from multiple aiming attempts and from
the extra extremal rays used by a Jacobian evaluation.
"""
from pathlib import Path
from functools import lru_cache
from types import SimpleNamespace
from collections import Counter
import ctypes as ct, os, sys, subprocess, time, json, hashlib
import numpy as np
import q4_core as qc
import p4_bond as pb
from q4_cpu import CPU, optlib
from q4_tune import dual

OUT=Path('r5rest_runs')
OUT.mkdir(exist_ok=True)
SO=OUT/'trace.so'
base_config=qc.read('models/f4n1.json')
assert base_config['slot']==11 and not base_config['cement']
# Start the search with a positive optical/mechanical buffer. Finalize separately.
config=dict(base_config,efl=49.500001,fno=4.07999995,gap=1e-6,reserve=1e-6,rim_scale=1.,rim_extra=1e-6)

def build():
    def capture(cmd,*,input,text,check):
        s=input
        def put(tag,code):
            nonlocal s
            assert s.count(tag)==1,tag
            s=s.replace(tag,tag+code)
        s='''static unsigned long long rays_run[5]={};
extern "C" void restore_counts(unsigned long long* x){
    for(int i=0;i<5;i++){x[i]=rays_run[i]; rays_run[i]=0;}
}
'''+s
        put('if(bad[b])return;', 'rays_run[radii?1:0]++;')
        put('for(int attempt=0;attempt<=it;attempt++){', 'rays_run[2]++;')
        put('double c=s[i],d=s[12+i],t=relative(s,i,wave);', 'rays_run[3]++;')
        put('if(retry)continue;', 'rays_run[4]++;')
        cmd[cmd.index('-o')+1]=str(SO)
        subprocess.run(cmd,input=s,text=True,check=True)
        (OUT/'source.sha256').write_text(hashlib.sha256(s.encode()).hexdigest()+'\n')
    save=pb.subprocess
    try:
        pb.subprocess=SimpleNamespace(run=capture)
        pb.build()
    finally:
        pb.subprocess=save
@lru_cache(1)
def library():
    l=ct.CDLL(str(SO.resolve()))
    for name in ('q4raw','q4final'):
        getattr(l,name).argtypes=getattr(optlib(),name).argtypes
    l.restore_counts.argtypes=[ct.c_void_p]
    l.restore_counts.restype=None
    return l

def count():
    vals=np.zeros(5,dtype=np.uint64)
    library().restore_counts(vals.ctypes.data)
    return dict(zip(('primary','edge','aim_trials','hit_trials','completed'),map(int,vals)))

@lru_cache(32)
def beam(mask,k,slot=11):
    f=CPU(dict(config,slot=slot),k)
    f.cfg=np.r_[f.cfg,float(mask)]
    f.lib=library()
    return f

def verify():
    for key in ('f4n1','f4c','f4gAlt'):
        x,I,d=qc.baseline(key)
        for mask in (0,8):
            f=beam(mask,7)
            original=CPU(config,7)
            original.cfg=f.cfg.copy()
            original.lib=pb.lib()
            x1=pb.union(x,mask)
            for r in (1,26):
                count()
                got=f(x1,r,4)
                out=count()
                expected=original(x1,r,4)
                assert got is not None and expected is not None
                assert out['primary']==f.N*15 and out['edge']==12*int(r>1)
                assert out['completed']==out['primary']+out['edge']
                for a,b in zip(got,expected):
                    np.testing.assert_array_equal(a,b)
                print(key,mask,r,out,float(np.linalg.norm(got[0][0])))
if __name__=='__main__':
    if sys.argv[1]=='build':build()
    verify()
