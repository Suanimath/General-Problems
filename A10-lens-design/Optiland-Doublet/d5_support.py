"""Plate-independent local lower bounds on the physical 16x64 sample.
Widths are in mm on the four *signed radii*, CT1, air gap, CT2.
Real equations with fixed binary quadrature. No floating judge claims.
"""
import ctypes as ct
import json,os,time,sys,subprocess,hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np
import r2_path as iv
from r3_stationary import report,exact
def code():
    return hashlib.sha256(Path('d5_support.cpp').read_bytes()+Path('r2_enclose.cpp').read_bytes()).hexdigest()
@lru_cache(None)
def build():
    dst=Path('runs/d5_support_'+code()[:18]+'.so')
    if not dst.exists():
        tmp=dst.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++','-std=c++17','-ffp-contract=off','-fno-fast-math','-fPIC','-shared','-O3','d5_support.cpp','-o',str(tmp)],check=True)
        tmp.replace(dst)
    f=ct.CDLL(str(dst)).d5support
    f.argtypes=[ct.c_void_p]*5+[ct.c_int,ct.c_void_p]
    return f

class Support:
    def __init__(self,key='d5_bphUpper',nr=16):
        d=report(key)
        exact(d) # front tangent physical stop, plane radius 6.25
        surf=d['prescription']['surfaces'][1:]
        self.spec=np.array([s['radius_mm'] for s in surf]+[s['thickness_after_mm']for s in surf],float)
        self.glass=np.array([g['refractive_indices_FdC']for g in d['geometry']['elements']],float)
        self.angles=np.array([[p.pair()for p in iv.sine_cosine(a)] for a in [0.,1.5,3.]])
        x,y,w=iv.grid(nr,4*nr);self.nodes=np.ascontiguousarray(np.column_stack([x,y,w/w.sum()]),float)
        self.n=nr
        self.meta=dict(key=key,score=float(d['score']),glass=self.glass.tolist(),spec=self.spec.tolist(),
           angles=self.angles.tolist(),nodes=hashlib.sha256(self.nodes.tobytes()).hexdigest(),nr=nr,
           digest=code(),coordinate=['R1','R2','R3','R4','CT1','air','CT2'])
    def evaluate(self,width):
        width=np.ascontiguousarray(np.broadcast_to(width,(7,)),float)
        assert min(width)>=0.
        out=np.empty((19,2))
        P=[self.spec,self.glass,width,self.angles,self.nodes]
        assert all(a.flags.c_contiguous and a.dtype==np.float64 for a in P)
        n=build()(*[a.ctypes.data for a in P],len(self.nodes),out.ctypes.data)
        if n==0:return dict(width=width.tolist(),bound=0.,status='unresolved')
        assert n==out.size and np.isfinite(out).all()
        if self.n==16:assert out[1,0]<=self.meta['score']<=out[1,1]
        return dict(width=width.tolist(),bound=out[0,0],status='enclosed',coefficients=out.tolist())
def run(tag='d5_supportFirst',key='d5_bphUpper',grid='16',pattern='0,.001,.002,.005,.01,.02,.05,.1'):
    t0=time.monotonic()
    f=Support(key,int(grid));doc=dict(**f.meta,rows=[])
    for p in pattern.split(','):
        z=np.array([float(v)for v in p.split('/')])
        if len(z)==2:z=np.repeat(z,[4,3])
        width=np.broadcast_to(z,(7,))
        rec=f.evaluate(width)
        rec['elapsed']=time.monotonic()-t0
        print(key,p,'>=',rec['bound'],round(rec['elapsed'],2),flush=True)
        doc['rows'].append(rec)
        Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
