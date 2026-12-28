"""Surface incidence forms for the cubic transverse aberration tensor.

The stop shift is a unimodular shear. Remove a single positive weight
exactly, then turn the remainder into a lower bound on the third-order
monochromatic image norm. No bound on the exact score is assumed.
"""
from r3_glass import G,V,names,unique,load,report,np,Path,json,Q
from r3_pencil import data
from r2_wave import terms,rms
import itertools


def surfaces(c,t,n,m,shift=0):
    one=1+n*0
    med=[one,n,one,m,one]
    y=[one,-shift];p=[one*0,one];weights=[];inc=[];shifts=[];P=0;heights=[];impulses=[]
    for j in range(4):
        x,z=med[j:j+2]
        a=[v+x*c[j]*u for u,v in zip(y,p)]
        inc.append(a);heights.append(y);impulses.append(p)
        shifts.append(y[1]/y[0])
        phi=(z-x)*c[j]
        P+=phi/(x*z)
        pp=[v-phi*u for u,v in zip(y,p)]
        w=y[0]*(pp[0]/(z*z)-p[0]/(x*x))
        weights.append(w)
        if j<3:y=[u+t[j]*v/z for u,v in zip(y,pp)]
        p=pp
    impulses.append(p)
    return np.array(inc),np.array(weights),P,shifts,heights,impulses


def test_exact(key):
    c,t,g=data(key)
    c,t=[[Q(w)for w in r]for r in (c,t)]
    n,m=map(Q,g[:,1])
    A,w,P,s,y,p=surfaces(c,t,n,m)
    B,w1,P1,s1,y1,p1=surfaces(c,t,n,m,Q(123,7))
    T=np.array([[1,-Q(123,7)],[0,1]],object)
    assert np.array_equal(B,A@T)and np.array_equal(w,w1)and P1==P
    assert all(y[j][0]*p[j][1]-y[j][1]*p[j][0]==1 for j in range(4))
    det=lambda a,b:a[0]*b[1]-a[1]*b[0]
    M=A.T@(w[:,None]*A)
    assert det(*M)==sum(w[j]*w[k]*det(A[j],A[k])**2 for j,k in itertools.combinations(range(4),2))
    for j,u in enumerate([n,1,m]):
        assert det(A[j],A[j+1])==u*(c[j]-c[j+1]+t[j]*c[j]*c[j+1])
    # Cross-check the whole identity independently against the paraxial wave path.
    y=[[Q(u)for u in r]for r in y];p=[[Q(u)for u in r]for r in p]
    def v(a,b):
        x,y=a;z,t=b
        return np.array([x*x*z*z,x*z*(x*t+y*z)/2,(x*x*t*t+y*y*z*z)/2,x*y*z*t])
    med=[Q(1),n,Q(1),m,Q(1)]
    t[-1]=-y[-1][0]/p[-1][0]
    w4=np.array([Q(0)]*4,object)
    for j in range(4):
        u,h=med[j:j+2]
        r=[x/u for x in p[j]];s=[x/h for x in p[j+1]]
        w4+=((u-h)*c[j]**3*v(y[j],y[j])+2*c[j]*(h*v(y[j],s)-u*v(y[j],r))
             -h*t[j]*v(s,s))
    assert list(w4)==[M[0,0],M[0,1],M[1,1]-P,M[1,1]]


def constants(R=6.25):
    a=np.sin(np.deg2rad([0.,1.5,3.]))**2
    return R**6/144.,R**4*a.mean()/6.,R**2*a.var()/8.,R**2*(a*a).mean()/8.


def eliminate(A,w,P,f,shift):
    a,b,d,e=constants()
    L0=2.*d*P/(4.*d+e)
    base=d*e*P*P/(4.*d+e)
    M=A.T@(w[:,None]*A)
    s,h,l=M[0,0],M[0,1],M[1,1]
    loss=a*s*s+b*h*h+(4.*d+e)*(l-L0)**2+base
    costs=[]
    for j in range(4):
        v=np.array([-A[j,1],A[j,0]])
        proj=A@v
        # Retain algebraic signs even when the form has two positive sources.
        proj[j]=0.
        bnd=np.dot(w,proj**2)-L0*v[1]**2
        den=v[0]**4/a+4.*v[0]**2*v[1]**2/b+v[1]**4/(4.*d+e)
        costs.append(base+bnd*bnd/den)
    scale=1.e3*f
    assert max(costs)<=loss+1.e-14
    return dict(petzval=P,cubic_um=scale*np.sqrt(loss),petzval_um=scale*np.sqrt(base),
        projection_um=(scale*np.sqrt(np.array(costs))).tolist(),
        shift=shift,components=[s,h,l-P,l],incidence=A.tolist(),signed=w.tolist(),
        d_um2=scale**2*(4.*d+e)*(l-L0)**2,det=np.linalg.det(M))


def inspect(key):
    c,t,g=data(key)
    n,m=g[:,1]
    f=100.+load(key)[0][8]
    A,w,P,shifts,y,p=surfaces(c,t,n,m)
    z,i,_=load(key)
    value=eliminate(A,w,P,f,0.)
    assert np.max(abs(np.array(value['components'])-terms(z,i)[0]))<1.e-12
    assert abs(np.linalg.norm(rms(terms(z,i)[0],f))-value['cubic_um'])<1.e-9
    tag=''.join('+' if r>0. else '-' for r in w)
    print(key,tag,'true,third,petzval,dual',np.round([20.*np.sqrt(report(key)['score']),value['cubic_um'],value['petzval_um'],*value['projection_um']],5))
    return dict(key=key,sign=tag,shifts=shifts,pupil=[r[0]for r in y],axial_p=[r[0] for r in p],
               score=report(key)['score'],**value)


def run():
    keys=['r3focus','r2pair01','r2flint00','r2flint01','r3split0','r3split1','r2finite',
          'r3_cubic_collimated','r3ray_ideal','r2fit180','r2reverse','r3skew_skew','r3ray_sine']
    vals=[]
    for key in keys:
        test_exact(key)
        vals.append(inspect(key))
    Path('runs/r3moments.json').write_text(json.dumps(vals,indent=2)+'\n')


if __name__=='__main__':run()
