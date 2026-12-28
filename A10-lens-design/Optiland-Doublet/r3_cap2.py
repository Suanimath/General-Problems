"""Interval derivatives on the two remaining physical design variables.
After Gaussian curvature and least-squares detector elimination, the
variables are thickness and EFL, both in millimetres.
"""
from r3_planar import *
import tempfile,ctypes as ct,subprocess


def compile2():
    p=Path('r2_enclose.cpp').read_text()
    src=p.split('struct XY {')[0].replace('constexpr int D=8','constexpr int D=2')
    assert 'constexpr int D=2' in src
    src+=Path('r3_cap2.cpp').read_text()
    with tempfile.TemporaryDirectory() as td:
        name=Path(td)/'cap2.so'
        subprocess.run(['g++','-std=c++17','-fPIC','-O3','-ffp-contract=off','-fno-fast-math','-shared',
              '-x','c++','-','-o',str(name)],input=src.encode(),check=True)
        lib=ct.CDLL(str(name))
        lib.begin2.argtypes=[ct.c_void_p]*4+[ct.c_int]
        lib.profile2.argtypes=[ct.c_void_p]*4+[ct.c_int,ct.c_void_p]
        lib.begin2.restype=lib.profile2.restype=ct.c_int
        return lib


class Test:
    def __init__(self,key):
        self.lib=compile2()
        self.key=key
        self.g=G[load(key)[1]]
        self.X=X=arrays(key)
        self.nodes,_,ang=pupil()
        a=[X,self.g,ang,self.nodes]
        assert all(t.flags.c_contiguous and t.dtype==np.float64 for t in a)
        n=self.lib.begin2(*[t.ctypes.data for t in a],len(self.nodes))
        assert n==9*len(self.nodes)
    def get(self,loc,extent,frame=None):
        if frame is None:frame=np.eye(2)
        loc=np.array([iv.bracket(q).pair() if isinstance(q,Q) else [q,q] for q in loc],float)
        extent=np.array(extent,dtype=float)
        output=np.zeros((15,2))
        args=[loc,frame,extent,self.nodes]
        assert all(t.flags.c_contiguous and t.dtype==np.float64 for t in args)
        n=self.lib.profile2(*[t.ctypes.data for t in args],len(self.nodes),output.ctypes.data)
        assert n==output.size and np.isfinite(output).all()and np.all(output[:,0]<=output[:,1])
        h=Interval(output[:,0],output[:,1])
        H=Interval(h.l[7:11].reshape(2,2),h.h[7:11].reshape(2,2))
        self.detector=h[11:]
        return h[0],h[1],h[2],h[3:5],h[5:7],H


def summary(r):
    m,v,b,g0,g,H=r
    arr=lambda t:np.stack((t.l,t.h),axis=-1).tolist()
    return dict(center=m.pair(),range=v.pair(),BFD=b.pair(),grad_at=arr(g0),grad=arr(g),H=arr(H))


def probe(key='r3focus'):
    t0=time.monotonic()
    test=Test(key)
    p=report(key)
    x=exact(p)
    for mag in [0.,.0001,.001,.01,.1]:
        r=test.get((x[5],x[7]),(mag,mag))
        print('width',mag,'center',r[0].pair(),'gradient',np.c_[r[3].l,r[3].h])
        print('H',r[-1].l,'to',r[-1].h,'seconds',time.monotonic()-t0)


if __name__=='__main__':probe(*sys.argv[1:])

