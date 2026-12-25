"""C09 multi-fidelity experiments: ray-rule bank and common LM driver."""
from dataclasses import asdict,dataclass
from time import perf_counter
import ctypes as ct
import numpy as np
from model import Model,Spec,lib,ptr,chi,public_nodes,axis_nodes,make_rule
from common import read,BASE
from quadrature import gaussian,rule,polar_data,split
from disk import nodes
from upstream import START

class Rule(ct.Structure):
    _fields_=[('nodes',ct.c_void_p),('mass',ct.c_void_p),('ref',ct.c_void_p),
              ('n',ct.c_int32),('m',ct.c_int32)]

lib.solve5.argtypes=[ptr,ptr,ct.POINTER(Rule),ct.c_int,np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS'),
    ct.c_int,ct.c_int,ct.c_int,ct.c_double,ct.c_double,ct.c_double,ptr,ct.c_void_p]
lib.solve5.restype=ct.c_int

def table(off,naxis=3,nwave=2):
    a,b=gaussian(axis_nodes()[:,0]**2,axis_nodes()[:,2],naxis)
    ax=list(zip(np.sqrt(a),np.zeros(naxis),b))
    return [(z,h,x,y,p*q) for z,p in zip(*gaussian(chi,np.ones(3),nwave)) for h in (0.,.7,1.)
            for x,y,q in (ax if h==0 else off)]

def bank():
    q8=nodes(read(BASE/'data/C05/minimum.json')['upper']['orbits'])
    s,w,m,v=polar_data()
    ring=sum((split(a,b,c) for a,b,c in zip(s,m,w)),[])
    return dict(F=make_rule(),W=rule(6),T=rule(3),D=rule(4),H=rule(5),
                Q=table(q8),R=table(q8,3,3),P=table(ring),U=rule('uniform'),I=rule('isotropic'))

@dataclass(frozen=True)
class Plan:
    path:str
    mu:float=.01
    rate:float=1./3
    floor:float=1.e-14
    def fill(self,keys):
        return np.array([keys.index(q) for q in self.path],dtype=np.int32)
class Engine:
    """One spec. The compiled solver sees arbitrary schedules, not benchmark scores."""
    def __init__(self,spec,rules=None):
        rules=bank() if rules is None else rules
        self.spec=spec
        self.keys=list(rules)
        self.models={name:Model(spec,z) for name,z in rules.items()}
        self.buffer=[]
        for name,grid in rules.items():
            m=self.models[name]
            weights=np.ascontiguousarray(np.array(grid)[:,4])
            refs=np.ascontiguousarray(m.ref,dtype=np.int32)
            if not (m.n<=256 and m.nodes.shape==(m.n,7) and len(refs)==len(weights)==m.nmain and
                    np.all((refs>=0)&(refs<=m.n))):
                raise ValueError('invalid rule dimensions')
            self.buffer.append((m.nodes,weights,refs,m.n,m.nmain))
        self.params=spec.params()
        self.engine=(Rule*len(rules))(*(Rule(a.ctypes.data,b.ctypes.data,c.ctypes.data,n,q) for a,b,c,n,q in self.buffer))
    def cost(self,path): return sum(self.models[k].n for k in path)
    def call(self,x,action,bj,br,plan,result,log=None):
        ret=lib.solve5(x,self.params,self.engine,len(self.keys),action,len(action),bj,br,
            float(plan.mu),float(plan.rate),float(plan.floor),result,None if log is None else log.ctypes.data)
        if ret:raise ValueError(ret)
    def run(self,x,plan,bj,br=None,history=False):
        if br is None:br=bj
        x=np.ascontiguousarray(x,dtype=float)
        if x.shape!=(5,) or not np.isfinite(x).all() or max(abs(x))>.1:raise ValueError('input')
        action=plan.fill(self.keys)
        y=np.empty(12)
        log=np.empty((len(action),13)) if history else None
        self.call(x,action,bj,br,plan,y,log)
        row=dict(x=y[:5],**{k:int(z) for k,z in zip(('dual','plain','steps','trials','accepted','invalid'),y[5:])})
        if history:row.update(history=log[:row['steps']])
        return row
def start(spec):
    return np.clip(np.array(START)*50/spec.f,-.1,.1)
DEVGLASS=[
    ('N-SK16','N-F2','N-SK16'),('N-SK4','N-F2','N-SK4'),('N-BAK4','N-F2','N-BAK4'),
    ('N-BK7','N-F2','N-BK7'),('N-SK16','N-SF2','N-SK16'),('N-LAK22','N-SF5','N-LAK22'),
    ('N-BAK4','N-SF5','N-SK16')]
def devspec(i):
    rng=np.random.default_rng([1209,i])
    f=rng.uniform(42.,65.)
    fn=rng.uniform(3.6,6.5)
    h=rng.uniform(13.,25.)
    t=tuple(np.array(Spec().t)*f/50*rng.uniform(.8,1.2,6))
    return Spec(f,fn,h,*DEVGLASS[i%len(DEVGLASS)],t=t)
if __name__=='__main__':
    e=Engine(Spec())
    print({k:m.n for k,m in e.models.items()})
    x=start(e.spec)
    for k in ['FFF','WWW','QQQ','TTQQQQQF','QQQQQQF','QQQFF','QQQQQWW','HHHHF']:
        r=e.run(x,Plan(k),366,history=True)
        print(k,r['dual'],r['plain'],e.models['F'].phi(r['x']),r['history'][:,6].round(4))
        last=x
        for i,row in enumerate(r['history']):
            g=e.models[k[i]]
            assert np.isclose(g.phi(row[:5]),row[7],rtol=1e-11)
            assert np.isclose(g.phi(last),row[6],rtol=1e-11)
            last=row[:5]

def extended():
    out=bank()
    off=np.array(read(BASE/'data/C10/six.json')['certificate']['xyw'])*[1,1,18]
    out['Z']=table(off,4,2)
    # Hold all three colors fixed to isolate the chromatic contribution.
    out['A']=table(off,4,3)
    return out
