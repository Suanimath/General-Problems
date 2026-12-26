"""CPU-only nonlinear order, phase bookkeeping and roundoff checks.

No model fitting. All Fourier fields are generated inside this file.
"""
import json
import numpy as np
from scipy.integrate import solve_ivp
import scipy

from formulas import METHODS


def norm(x):
    return float(np.linalg.norm(np.asarray(x,dtype=np.complex128).ravel()))


def linear(t,d,f):
    e=np.exp(-d*t)
    phi=np.divide(-np.expm1(-t*d),d,out=np.full_like(d,t),where=d!=0)
    return e,phi*f


def integrate(problem,method,steps,rule="alternate",start_sign=1,*,direct=False,
              precision=64,compensate=True):
    """One RHS per half-step after s-1 averaged Lawson RK4 starts.

    Direct form stores all states and single-phase RHS. Its state layout,
    coefficients, summation and transport differ from the transposed form.
    """
    h=problem.end/steps
    dtype=np.float64 if precision==64 else np.float32
    cdtype=np.complex128 if precision==64 else np.complex64
    rd=cdtype if np.iscomplexobj(problem.initial) else dtype
    w=problem.initial.astype(rd)
    f=problem.force.astype(rd)
    d=problem.damping.astype(dtype)
    s=method.steps
    a,b,c=[np.array(x,dtype=dtype) for x in method.floats()]
    e,g=linear(h,d,f)
    r,g2=linear(.5*h,d,f)
    em1=np.expm1(-d*h)
    v=np.zeros((s-1,)+w.shape,dtype=rd)
    lost=np.zeros_like(w)
    if direct:
        e_j,g_j=zip(*(linear((j+1)*h,d,f) for j in range(s)))
        states,slopes=[],[]
    saves=[]
    queries=0
    for n in range(steps):
        t=n*h
        sign=start_sign*(-1)**n
        if rule=="single":
            sign=start_sign
        def rhs(y,sn,frac=0.):
            nonlocal queries
            queries+=1
            return problem.rhs(t+frac*h,y,sn).astype(rd)
        def mean(y,frac):
            return (rhs(y,1,frac)+rhs(y,-1,frac))*.5
        if n<s-1:
            single=rhs(w,sign)
            first=.5*(single+rhs(w,-sign))
            b_n=first if rule in ("average","wrong") else single
            h2=r*w+g2
            k2=mean(h2+.5*h*r*first,.5)
            k3=mean(h2+.5*h*k2,.5)
            k4=mean(e*w+g+h*r*k3,1.)
            delta=h/6.*(e*first+2*r*(k2+k3)+k4)
        else:
            b_n=mean(w,0.) if rule=="average" else rhs(w,sign)
            if not direct:
                delta=e*(h*b[0]*b_n+v[0])
        if direct:
            states.insert(0,w)
            slopes.insert(0,b_n)
            if n<s-1:
                w=e*w+g+delta
            else:
                w=sum(a[j]*(e_j[j]*states[j]+g_j[j])+h*b[j]*e_j[j]*slopes[j]
                      for j in range(s))
            states,slopes=states[:s-1],slopes[:s-1]
        else:
            # Keep only s-1 transported increments. The A coefficients are
            # never used here. F at the first stage is signed even at startup.
            for j in range(s-1):
                tail=v[j+1] if j+1<s-1 else 0.
                v[j]=c[j]*delta+e*(h*b[j+1]*b_n+tail)
            inc=em1*w+g+delta
            if compensate:
                inc-=lost
            tmp=w+inc
            if compensate:
                lost=(tmp-w)-inc
            w=tmp
        assert w.dtype==rd
        saves.append(w)
    expected=min(steps,s-1)*8+max(0,steps-s+1)*(2 if rule=="average" else 1)
    assert queries==expected
    return np.array(saves)


class Manufactured:
    """Smooth nonautonomous ODE with a known exact solution and a quadratic perturbation."""
    end=1.5
    damping=np.array([0.,.45,1.2])
    force=np.array([.17,-.08,.23])

    @staticmethod
    def exact(t):
        return np.array([.6*np.sin(2.3*t)+.35,.24*np.cos(3.1*t),.5*np.sin(1.5*t+.3)])

    def __init__(self):
        self.initial=self.exact(0.)

    def rhs(self,t,y,sign):
        u=self.exact(t)
        dx,dy,dz=y-u
        x,v,z=y
        exact_rhs=np.array([1.38*np.cos(2.3*t),-.744*np.sin(3.1*t),.75*np.cos(1.5*t+.3)])
        main=exact_rhs+self.damping*u-self.force+np.array(
                [1.15*dy+dz*dx,-.95*dx+dz*dy,.78*dx-dy*dx])
        alias=np.array([.72*x*v+.11*z+.04,.58*z*x-.22*v,.35*v*z-.17*x*x+.06*np.cos(t)])
        return main+sign*alias


class Periodic:
    """Single-step perturbed grid vs continuous, unaliased Fourier bracket.

    Full complex FFT, x/y axes, diagonal pair of quarter-cell shifts.
    All arrays are normalized Fourier coefficients, no Nyquist modes.
    """
    end=.36
    m=24

    def __init__(self):
        m=self.m
        a=np.rint(m*np.fft.fftfreq(m)).astype(int)
        x,y=np.meshgrid(a,a,indexing="ij")
        q=x*x+y*y
        keep=(q>0)&(9*q<2*m*m)
        self.mode=x,y
        self.keep=keep
        self.N=int(np.count_nonzero(keep))
        self.large=(x[keep]%(2*m),y[keep]%(2*m))
        self.mean=np.array([.52,-.31])
        inv=np.divide(1.,q,out=np.zeros_like(q,dtype=float),where=keep)
        self.damping=.09+.006*q
        self.force=np.zeros((m,m),complex)
        self.force[0,4]=self.force[0,-4]=-.9
        init=np.random.default_rng(4126).standard_normal((m,m))
        z=np.fft.fft2(init,norm="forward")*(1+q/14.)**(-.58)*keep
        self.initial=z*(.83/np.sqrt(np.sum(inv*abs(z)**2)))
        phase=np.exp(1j*np.pi*(x+y)/(2*m))
        deriv=1j*np.stack((y*inv,-x*inv,x,y))
        self.tables={np.dtype(prec):(phase.astype(prec),deriv.astype(prec))
                     for prec in (np.complex128,np.complex64)}

    def rhs(self,t,w,sign):
        phase,deriv=self.tables[w.dtype]
        if sign<0:
            phase=phase.conj()
        return self.keep*self.product(deriv*(w*phase))*phase.conj()

    def product(self,coeff):
        coeff[:2,0,0]=self.mean
        u,v,wx,wy=np.fft.ifft2(coeff,norm="forward").real
        return -np.fft.fft2(u*wx+v*wy,norm="forward")

    def padded(self,w):
        # Independent spatial reference. At side 2*m no aliased interaction
        # can reach the retained set, including diagonal modes.
        g=self.tables[np.dtype(np.complex128)][1]
        buf=np.zeros((4,2*self.m,2*self.m),complex)
        buf[:,self.large[0],self.large[1]]=(g*w)[:,self.keep]
        out=np.zeros_like(w)
        out[self.keep]=self.product(buf)[self.large]
        return out

    def direct(self,w):
        """Pairwise unordered Galerkin convolution including mean drift."""
        x,y=self.mode
        out=-1j*(x*self.mean[0]+y*self.mean[1])*w
        keep=self.keep
        ax,ay=x[keep],y[keep]
        i,j=np.triu_indices(len(ax),k=1)
        X,Y=ax[i]+ax[j],ay[i]+ay[j]
        valid=(9*(X*X+Y*Y)<2*self.m**2)&(X*X+Y*Y>0)
        i,j=i[valid],j[valid]
        z=w[keep]
        q=ax*ax+ay*ay
        terms=(ax[i]*ay[j]-ay[i]*ax[j])*(1/q[j]-1/q[i])*z[i]*z[j]
        np.add.at(out,(X[valid],Y[valid]),terms)
        return out

    def reference(self,tol):
        def func(t,z):
            w=np.zeros_like(self.initial)
            w[self.keep]=z
            return (-self.damping*w+self.force+self.padded(w))[self.keep]
        sol=solve_ivp(func,[0.,self.end],self.initial[self.keep],method="DOP853",
                      rtol=tol,atol=.01*tol)
        assert sol.success
        result=np.zeros_like(self.initial)
        result[self.keep]=sol.y[:,-1]
        return result,sol.nfev


def convergence(values):
    return dict(error=list(map(float,values)),order=np.log2(np.array(values[:-1])/values[1:]).tolist())


def manufactured():
    p=Manufactured()
    counts=(48,96,192,384,768,1536)
    report=dict(steps=counts)
    for key,m in METHODS.items():
        result={}
        for rule,sgn in (("average",1),("alternate",1),("alternate",-1),("wrong",1)):
            err=[]
            for n in counts:
                y=integrate(p,m,n,rule,sgn)
                exact=p.exact(p.end*np.arange(1,n+1)/n).T
                err.append(float(np.max(np.linalg.norm(y-exact,axis=1))))
            row=convergence(err)
            expect={"average":4,"alternate":min(m.w+1,4),"wrong":1}
            assert abs(row["order"][-1]-expect[rule])<.09
            result[f"{rule}_{sgn}"]=row
        report[key]=result
    return report


def transform_check(p):
    records={}
    for key,m in METHODS.items():
        rm=[]
        for rule in ("alternate","average"):
            a=integrate(p,m,42,rule,direct=True)
            b=integrate(p,m,42,rule)
            rm.append(max(norm(u-v)/norm(v) for u,v in zip(a,b)))
        records[key]=rm
        assert max(rm)<1.e-12
    return records


def spatial():
    p=Periodic()
    z=p.initial
    l,r=p.rhs(0.,z,1),p.rhs(0.,z,-1)
    ref=p.padded(z)
    paired=norm(.5*(l+r)-ref)/norm(ref)
    direct=norm(p.direct(z)-ref)/norm(ref)
    alias=norm(.5*(l-r))/norm(ref)
    assert max(direct,paired)<5.e-15 and alias>.01
    a,na=p.reference(2.e-12)
    b,nb=p.reference(1.e-13)
    counts=(24,48,96,192,384,768)
    out=dict(m=p.m,modes=p.N,steps=counts,end=p.end,
             spatial_pair=paired,spatial_direct=direct,alias=alias,
             reference_calls=[na,nb],reference_gap=norm(a-b)/norm(b),
             direct_vs_transposed=transform_check(p))
    for key,m in METHODS.items():
        result={}
        for rule in ("alternate","average"):
            y=[integrate(p,m,n,rule)[-1] for n in counts]
            result[rule]=convergence([norm(t-b)/norm(b) for t in y])
            expect=4 if rule=="average" else min(m.w+1,4)
            assert abs(result[rule]["order"][-1]-expect)<.08
            assert result[rule]["error"][-1]>100*out["reference_gap"]
            if rule=="alternate":
                result["roundoff"]={}
                for k in (False,True):
                    err=[]
                    for n,t in zip(counts,y):
                        other=integrate(p,m,n,rule,precision=32,compensate=k)[-1]
                        gap=norm(other-t)/norm(t)
                        assert 0.<gap<1.e-4
                        err.append(gap)
                    result["roundoff"]["with" if k else "without"]=err
        out[key]=result
    # A single fixed phase converges to a different semidiscrete equation.
    m=METHODS["double6"]
    out["same_phase"]=convergence(
      [norm(integrate(p,m,n,"single")[-1]-b)/norm(b) for n in counts])
    return out


def check():
    return dict(numpy=np.__version__,scipy=scipy.__version__,ode=manufactured(),fourier=spatial())


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(check(),indent=2,allow_nan=False))
