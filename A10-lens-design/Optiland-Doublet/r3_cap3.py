"""Interval Hessian in physical coordinates for the remaining pair.
Share the first two surfaces and the merit calculation with r3_cap2.
"""
from r3_cap2 import *


def build(implementation='r3_cap3.cpp'):
    p=Path('r2_enclose.cpp').read_text().split('struct XY {')[0].replace('constexpr int D=8','constexpr int D=3')
    assert 'constexpr int D=3' in p
    c=Path('r3_cap2.cpp').read_text()
    prefix=c.split('struct Last {')[0].replace('j<3;j++','j<2;j++')
    suffix='}\nextern "C" int begin2'+c.split('extern "C" int begin2')[1]
    suffix=suffix.replace('j<3;j++','j<2;j++')
    assert prefix.count('j<2;j++')==suffix.count('j<2;j++')==1
    src=p+prefix+Path(implementation).read_text()+suffix
    with tempfile.TemporaryDirectory()as td:
        name=Path(td)/'cap3.so'
        subprocess.run(['g++','-std=c++17','-fPIC','-O3','-ffp-contract=off','-fno-fast-math','-shared',
              '-x','c++','-','-o',str(name)],input=src.encode(),check=True)
        lib=ct.CDLL(str(name))
        lib.begin2.argtypes=[ct.c_void_p]*4+[ct.c_int]
        lib.profile2.argtypes=[ct.c_void_p]*4+[ct.c_int,ct.c_void_p]
        lib.begin2.restype=lib.profile2.restype=ct.c_int
    return lib


class Cap3:
    def __init__(self,key='r3focus',implementation='r3_cap3.cpp'):
        self.lib=build(implementation)
        self.key=key
        self.g=G[load(key)[1]]
        self.X=X=arrays(key)
        self.nodes,_,ang=pupil()
        a=[X,self.g,ang,self.nodes]
        assert all(t.flags.c_contiguous and t.dtype==np.float64 for t in a)
        n=self.lib.begin2(*[t.ctypes.data for t in a],len(self.nodes))
        assert n==9*len(self.nodes)
    def get(self,loc,extent,frame=None):
        if frame is None:frame=np.eye(3)
        loc=np.array([iv.bracket(q).pair() if isinstance(q,Q) else [q,q] for q in loc],float)
        extent=np.array(extent,dtype=float)
        output=np.zeros((22,2))
        args=[loc,frame,extent,self.nodes]
        assert all(t.flags.c_contiguous and t.dtype==np.float64 for t in args)
        assert loc.shape==(3,2) and extent.shape==(3,)and frame.shape==(3,3)
        n=self.lib.profile2(*[t.ctypes.data for t in args],len(self.nodes),output.ctypes.data)
        assert n==output.size and np.isfinite(output).all()and np.all(output[:,0]<=output[:,1])
        h=Interval(output[:,0],output[:,1])
        H=Interval(h.l[9:18].reshape(3,3),h.h[9:18].reshape(3,3))
        self.detector=h[18:]
        return h[0],h[1],h[2],h[3:6],h[6:9],H


def probe(key='r3focus',imp='r3_cap3.cpp',tag='r3cap3'):
    t=time.monotonic();a=Cap3(key,imp)
    x=exact(report(key))
    loc=(x[2],x[5],Q(101))
    z=a.get(loc,(0.,0.,0.))
    H=(z[-1].l+z[-1].h)/2
    print('center',z[0].pair(),'gradient',np.c_[z[3].l,z[3].h],'H',H)
    print('det',np.linalg.det(H),'eigenvalues',np.linalg.eigvalsh(H))
    s=np.linalg.cholesky(H[:2,:2])
    L=np.eye(3);L[:2,:2]=np.linalg.inv(s.T);L[:2,2]=-np.linalg.solve(H[:2,:2],H[:2,2])
    print('frame',L,'normalized',L.T@H@L)
    test=[]
    for mag in (0.,.0002,.001,.005,.02,.08,.3):
        width=np.array([.02,.02,2.])*mag
        b=a.get(loc,width,L)
        h=b[-1]
        radius=np.maximum(abs(h.l),abs(h.h))
        mu=min(h.l[0,0],h.l[1,1])-radius[0,1]
        mixed=np.linalg.norm(radius[:2,2])
        schur=h.l[2,2]-mixed**2/mu if mu>0 else -1.
        print('width',mag,'mu',mu,'mixed',mixed,'schur',schur,'sec',round(time.monotonic()-t,2))
        test.append(dict(mag=mag,width=width.tolist(),summary=summary(b)))
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(summary=summary(z),L=L.tolist(),test=test),indent=2)+'\n')


if __name__=='__main__':probe(*sys.argv[1:])

