"""Two-sided chromatic selection in an exact d-line gap chart."""
from r3_contact import *
from base import grid,measure
import ctypes as ct
import tempfile,subprocess


SCALE=np.array([.045,.21,.11,.009,.14,.060,.0008])
EPS=2.e-5
FIXED=100.999997
RIDGE=.085
ANGLES=np.sin(np.arange(3)*np.pi/120)


def chart(key,f=FIXED):
    c,t,g=data(key)
    p=Split(c,t,g)
    A=p.b+p.u*p.v/p.m
    return np.array([p.b,p.r,p.tau,p.d[1],p.v,p.u,p.d[3]-A,p.f if f is None else f])


def build(a,G):
    b,r,h,d,v,u,shift,f=a
    c,t,D=rebuild(b,r,h,d,v,u,*G[:,1])
    t[3]+=shift
    return np.array(c)/f,np.array(t)*f


def image(a,g,nodes,mode=1):
    c,t=build(a,g)
    test=Contact(c,t,g,a[-1]);test.panels(nodes)
    x,p=test.forward(test.q)
    w=couple2(test.s,test.imag)
    ref=test.inverse(w)
    delta=couple2(x,p)-ref
    if mode==0:
        return a[-1]*1.e3*(a[0]*delta[...,2:]-a[1]*delta[...,:2])
    B=adj(test.inverse_derivative(w))
    return mat(B,delta)[...,:2]*a[-1]*1.e3


def canonical(V,nodes):
    w=nodes[None,None,:,2,None]/3.
    out=V.copy()
    # Each node stands for two reflected directions. The x-centroid
    # cancels exactly. The y-centroid is shared by all three colours.
    out[...,1,:]-=np.sum(w*V[...,1,:],axis=(1,2),keepdims=True)
    return (out*np.sqrt(w[...,None,:]/3.)).reshape(-1,V.shape[-1])


@lru_cache(None)
def bridge():
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp)/'bridge.so'
        subprocess.run(['g++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off','-fPIC',
                        '-shared','r3_bridge.cpp','-o',str(dest)],check=True)
        lib=ct.CDLL(str(dest));V=ct.c_void_p
        lib.transfer.argtypes=[V]*5+[ct.c_int,ct.c_int,ct.c_double]+[V]*4
        lib.transfer.restype=None
        lib.local_step.argtypes=[V,ct.c_double,V];lib.local_step.restype=None
    return lib


def normal(A,lam=RIDGE):
    buf=A[np.tril_indices(8)].copy()
    v=np.empty(10)
    bridge().local_step(buf.ctypes.data,lam,v.ctypes.data)
    t=-np.linalg.solve(A[1:,1:]+lam*np.eye(7),A[1:,0])
    predicted=A[0,0]+t@A[1:,0]
    assert np.max(abs(v[3:]-t))<2.e-7*(1+np.max(abs(t)))
    assert abs(predicted-v[0])<1.e-8*(1+A[0,0])
    return v


def transfer(g,par,nodes,mode=1,eps=EPS,sc=SCALE):
    N=len(nodes);d=9*N
    L=np.empty((8,4,d));R=np.empty((8,10,d));M=np.empty((3,3,N,2,8));z=np.empty(9)
    inputs=[g,par,sc,nodes,ANGLES,L,R,M,z]
    assert all(a.dtype==np.float64 and a.flags.c_contiguous for a in inputs)
    args=[a.ctypes.data for a in inputs]
    bridge().transfer(*args[:5],N,mode,eps,*args[5:])
    V=canonical(M,nodes)
    return L,R,M,z,V.T@V


def nomcheck():
    rows=[]
    for v in read('runs/r3contact.json')['cases']:
        key=v['key']
        q=chart(key,None);z,i,s=load(key)
        # The unused air-stop fraction is a gauge for a tangent stop.
        assert s==10
        z[7]=.5
        g=G[i]
        nodes=grid(12)[0][1:7]
        check=[]
        for mode in range(2):
            L,R,M,y,A=transfer(g,q,nodes,mode)
            assert np.max(abs(z-y))<2.e-9,(key,z,y)
            ref=image(q,g,nodes,mode)
            x0=np.max(abs(ref-M[...,0]))
            eye=np.diag(SCALE*EPS*2)
            deriv=np.stack([(image(q+t,g,nodes,mode)-image(q-t,g,nodes,mode))/(EPS*4.)
                           for t in np.pad(eye,((0,0),(0,1)))],axis=-1)
            dx=np.max(abs(M[...,1:]-deriv))
            assert x0<4.e-9 and dx<5.e-5,(key,x0,dx)
            w=normal(A)
            check.append(dict(mode=mode,residual_gap=x0,jacobian_gap=dx,rms=math.sqrt(w[1]),
                               predicted=math.sqrt(w[0]),step=w[3:].tolist()))
        # Independent full-grid contact check with explicit reflection.
        # Unpaired azimuths are tiny horizontal offsets in the native nodes.
        complete=pupil()[0]
        _,_,_,_,gram=transfer(g,q,complete)
        reference=v['records']['linear']['rms_um']
        value=float(np.sqrt(gram[0,0]))
        assert abs(value-reference)<1.e-8,(key,value,reference)
        print(key,value,'score',w[1]/400.,'delta',w[0]/400.,'jac',dx)
        rows.append(dict(key=key,shape_error=float(np.max(abs(z-y))),rms_um=value,
                    reference_um=reference,panels=check))
    Path('runs/r3bridge_check.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':nomcheck()

