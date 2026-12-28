"""Certified local profile of the entire preserved-spectrum curve.
The coordinate is a change in rear lens axial thickness, in mm."""
import ctypes as ct, subprocess,time,tempfile
from r3_contour import *
from r2_path import bracket,Interval,box


def series(n,p0,scale):
    assert n.degree()<8
    return [sum(Q(n.nth(j))*comb(j,k)*p0**(j-k)for j in range(k,n.degree()+1))/scale**k
        if k<=n.degree() else Q(0) for k in range(8)]


def tensors(geom,f,u):
    q=readopt(Path('models/r3focus.report.json'))
    d,c,t,g,second,n,m=q
    bfd=Q(d['prescription']['surfaces'][-1]['thickness_after_mm'])
    one=geom[0][0]**0
    coef=[]
    for x,y in list(geom)+[(one*sp.Rational(bfd),one)]:
        weight=Q(y.eval(u))
        coef.append([[bracket(v/weight).pair()for v in series(q,u,f)]for q in (x,y)])
    coef=np.asarray(coef)
    assert coef.shape==(8,2,8,2)
    spec=np.array([n,m],dtype=float)
    angles=np.array([[x.pair()for x in sine_cosine(a)]for a in [0.,1.5,3.]])
    px,py,w=grid(16,64)
    nodes=np.column_stack((px,py,w/w.sum()))
    return coef,spec,angles,nodes


def makefun(lib,tables):
    func=ct.CDLL(str(lib)).leaf_moments
    func.argtypes=[ct.c_void_p]*4+[ct.c_int,ct.c_void_p,ct.c_void_p]
    func.restype=ct.c_int
    def evaluate(x):
        d=np.array(x.pair())
        out=np.empty((4,7,2))
        assert all(a.flags.c_contiguous and a.dtype==np.float64 for a in (*tables,d,out))
        code=func(*[a.ctypes.data for a in tables],len(tables[-1]),d.ctypes.data,out.ctypes.data)
        if not code:return None
        assert code==out.size and np.isfinite(out).all()
        return Interval(out[:,:,0],out[:,:,1])
    return evaluate


def poly(coef,bound,x,k):
    y=bound[6]*comb(6,k)
    for j in range(5,k-1,-1):y=coef[j]*comb(j,k)+x*y
    return y


def central(fun,e,center=None):
    if center is None:center=fun(box(0.))
    z=Interval(-e,e)
    bound=fun(z)
    if bound is None:return None
    fac=box(2500.)/9.
    E=bound[3]
    X=center[3]
    grad=X[1]*fac
    value=X[0]*fac
    h=2.*poly(X,E,z,2)*fac
    d0=-center[1,0]/center[2,0]
    d_gain=d0.square()*center[2,0]*fac
    rec=dict(radius_mm=e,center_relative_to_reference=d0.pair(),focus_gain=d_gain.pair(),
         gradient=grad.pair(),value=value.pair(),hessian=h.pair(),
         taylor_center=[x.pair() for x in X],sixth_order=E[6].pair())
    if h.l>0.:
        r=-grad/h
        rec['delta_mm']=r.pair()
        rec['possible_gain']=(d_gain+grad.square()/(2.*h)).pair()
        rec['worst_endpoint']=(value+.5*h*box(e).square()-absmax(grad)*e).pair()
    return rec


def absmax(x):return max(-x.l,x.h)


def run():
    start=time.monotonic()
    q,geom,_,f,u=build()
    data=tensors(geom,f,u)
    with tempfile.TemporaryDirectory()as tmp:
        so=Path(tmp)/'leaf.so'
        subprocess.run(['g++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off',
                        '-shared','-fPIC','r3_leaf.cpp','-o',str(so)],check=True)
        fun=makefun(so,data)
        ctr=fun(box(0.))
        for e in [0.04,0.02,0.01,0.005,0.0025,0.00125,0.000625,0.0003125]:
            a=central(fun,e,ctr)
            print('trial',e,None if not a else (a['hessian'],a['gradient']))
            if a and 'delta_mm' in a and max(map(abs,a['delta_mm']))<e and a['worst_endpoint'][0]>.00431:break
        assert a and 'delta_mm' in a and a['worst_endpoint'][0]>.00431
        a['reference_u_mm']=float(f*u)
        a['seconds']=time.monotonic()-start
        print('enclosed remaining gain',a['possible_gain'],'delta',a['delta_mm'])
        Path('runs/r3leaf.json').write_text(json.dumps(a,indent=2)+'\n')


if __name__=='__main__':run()
