"""Interval-valued Taylor polynomial of the exact three-field merit after
eliminating the physical detector. The remainder scales with the (K+1)th
power of the infinity norm of the normalised coordinate.
"""
from r3_cap3 import *
from math import comb
import itertools


def src(order,impl='r3_cap3.cpp'):
    p=Path('r2_enclose.cpp').read_text().split('struct J {')[0]
    p=p.replace('constexpr int D=8, K=D*(D+1)/2;',f'constexpr int D=3, K={int(order)};')
    assert 'constexpr int D=3' in p
    c=Path('r3_cap2.cpp').read_text()
    prefix=c.split('struct Last {')[0].replace('j<3;j++','j<2;j++')
    suffix='}\nextern "C" int begin2'+c.split('extern "C" int begin2')[1].split('put(score.c)')[0]
    suffix=suffix.replace('j<3;j++','j<2;j++').replace('height=I(1.);','tables();height=I(1.);')
    assert prefix.count('j<2;j++')==suffix.count('j<2;j++')==1
    body=(prefix+Path(impl).read_text()+suffix).replace('.v.a','.span().a')
    return p+Path('r3_polynomial.cpp').read_text()+body+'''
        for(int k=0;k<NS;k++){
            for(int j=0;j<3;j++)result[pos++]=powers[k][j];
            put(score.a[k]);
        }
        result[pos++]=score.err;put(c.span());put(b.span());put(optic.B.span());
        return pos;
    }catch(Invalid&){return 0;}
}
'''


def polybuild(order,impl):
    with tempfile.TemporaryDirectory()as td:
        name=Path(td)/'model.so'
        subprocess.run(['g++','-std=c++17','-fPIC','-O3','-ffp-contract=off','-fno-fast-math','-shared',
              '-x','c++','-','-o',str(name)],input=src(order,impl).encode(),check=True)
        lib=ct.CDLL(str(name))
        lib.begin2.argtypes=[ct.c_void_p]*4+[ct.c_int]
        lib.profile2.argtypes=[ct.c_void_p]*4+[ct.c_int,ct.c_void_p]
        lib.begin2.restype=lib.profile2.restype=ct.c_int
    return lib


class Polynomial:
    def __init__(self,order,key='r3focus',impl='r3_cap3.cpp'):
        self.lib=polybuild(order,impl)
        self.order=order;self.key=key
        self.g=G[load(key)[1]]
        self.X=X=arrays(key)
        self.nodes,_,ang=pupil()
        a=[X,self.g,ang,self.nodes]
        assert all(t.flags.c_contiguous and t.dtype==np.float64 for t in a)
        n=self.lib.begin2(*[t.ctypes.data for t in a],len(self.nodes))
        assert n==9*len(self.nodes)
    def get(self,loc,extent,frame):
        loc=np.array([iv.bracket(q).pair() if isinstance(q,Q) else [q,q] for q in loc],float)
        extent=np.array(extent,dtype=float)
        output=np.zeros(5*comb(self.order+3,3)+7)
        args=[loc,frame,extent,self.nodes]
        assert all(t.flags.c_contiguous and t.dtype==np.float64 for t in args)
        assert loc.shape==(3,2) and extent.shape==(3,)and frame.shape==(3,3)
        n=self.lib.profile2(*[t.ctypes.data for t in args],len(self.nodes),output.ctypes.data)
        if not n:raise ArithmeticError('interval contains a singularity')
        a=output[:-7].reshape(-1,5)
        assert n==output.size and np.isfinite(output).all()and np.all(a[:,3]<=a[:,4])
        g=a[:,:3].astype(np.int32)
        assert np.array_equal(g,a[:,:3]) and len(np.unique(g,axis=0))==len(g)
        assert np.sum(g,axis=1).max()==self.order and g.min()==0
        return dict(location=loc.tolist(),extent=extent.tolist(),frame=frame.tolist(),order=self.order,
                    exponents=g.tolist(),bounds=a[:,3:].tolist(),tail=float(output[-7]),
                    norm=output[-6:-4].tolist(),inner=output[-4:-2].tolist(),B0=output[-2:].tolist())


def run(tag='r3poly4',order=4,a=.111,b=.059,c=2.,key='r3focus',impl='r3_cap3.cpp'):
    t=time.monotonic()
    test=Polynomial(order,key,impl)
    x=exact(report(key))
    loc=(x[2],x[5],Q(101))
    L=np.array(read('runs/r3cap3.json')['L'])
    print('start',time.monotonic()-t,loc,L)
    d=test.get(loc,(a,b,c),L)
    power=np.sum(d['exponents'],axis=1)
    terms=np.max(np.abs(d['bounds']),axis=1)
    absdeg=np.bincount(power,weights=terms)
    print('degree norm',absdeg,'tail',d['tail'],'time',time.monotonic()-t)
    print('low orders',np.mean(d['bounds'],axis=1)[:10])
    d.update(key=key,impl=impl,seconds=time.monotonic()-t,degree_norms=absdeg.tolist(),
             src=sha256(src(order,impl).encode()).hexdigest())
    Path('runs/'+tag+'.json').write_text(json.dumps(d,indent=2)+'\n')


if __name__=='__main__':run(*sys.argv[1:2],*map(int,sys.argv[2:3]),*map(float,sys.argv[3:6]),*sys.argv[6:])

