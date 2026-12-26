"""Exact coordinates for the two sides of the aperture in this Double Gauss.
Both sides are parameterized FROM the outside TO the stop. Power is in 1/mm.
No lens template or catalogue preference is used to specify a Gaussian matrix.
"""
from base_dg import *
from kernel import parax
REV=np.array([3,1,2,0])
# half row = 5 curvatures x100, three glass thicknesses and one air space
# in traversal order t0, g, t2, t3, then indices transposed as d[3], C[3], F[3].
def half(z,right=False):
    z=np.asarray(z)
    if right:
        return np.concatenate([-z[...,9:4:-1],z[...,17:13:-1],z[...,24:21:-1],
                               z[...,30:27:-1],z[...,36:33:-1]],axis=-1)
    return np.concatenate([z[...,:5],z[...,10:14],z[...,19:22],z[...,25:28],z[...,31:34]],axis=-1)
def join(a,b,sensor):
    a,b=np.broadcast_arrays(a,b)
    z=np.concatenate([a[...,:5],-b[...,4::-1],a[...,5:9],b[...,8:4:-1],
               np.broadcast_to(np.asarray(sensor),a.shape[:-1])[...,None],a[...,9:12],b[...,11:8:-1],
               a[...,12:15],b[...,14:11:-1],a[...,15:18],b[...,17:14:-1]],axis=-1)
    return np.ascontiguousarray(z)

def translation(t):
    t=np.asarray(t,dtype=float);x=np.zeros_like(t)
    return np.stack([x+1.,t,x,x+1.],axis=-1)
def product(a,b):
    a00,a01,a10,a11=np.moveaxis(a,-1,0)
    b00,b01,b10,b11=np.moveaxis(b,-1,0)
    return np.stack([a00*b00+a01*b10,a00*b01+a01*b11,
                    a10*b00+a11*b10,a10*b01+a11*b11],axis=-1)
def matrix(a,line=0):
    h=np.asarray(a)
    s=9+line*3
    n=[1.,h[...,s],1.,h[...,s+1],h[...,s+2],1.]
    x=np.zeros(h.shape[:-1],dtype=float)
    A,B,C,D=x+1.,x.copy(),x.copy(),x+1.
    for j in range(5):
        p=.01*h[...,j]*(n[j+1]-n[j])
        C=C-p*A;D=D-p*B
        if j<4:
            d=h[...,5+j]/n[j+1]
            A=A+d*C;B=B+d*D
    return np.stack([A,B,C,D],axis=-1)
def para(a,b,line=0):
    return product(matrix(b,line)[...,REV],product(translation(FIXED.sum()),matrix(a,line)))

def symmetric(a,beta,f=CODE_F):
    """Given a paraxial pupil-height ratio and BFL/f, return the target for
    each half. The symmetry plane is the midpoint of the *fixed* air interval.
    The actual stop and the first-order entrance pupil do not move to that plane.
    """
    a,beta=np.broadcast_arrays(np.asarray(a,float),np.asarray(beta,float))
    require(np.all(np.abs(a)>1.e-6),'pupil height')
    mid=np.stack([a,(1.-beta)*a*f,-.5/(a*f),(.5+.5*beta)/a],axis=-1)
    return product(translation(-.5*FIXED.sum()),mid)

def variables(h):
    return np.asarray(h)[...,[1,2,3,5,7,8]]

def factor(target,shape,n,strict=True):
    """Solve air gap and both outer curvatures for any fixed inner shape.
    n holds d, C, F indices of the three glasses IN TRAVERSAL ORDER.
    Nonfinite or near-singular recipes raise or are marked by NaN.
    """
    A,B,C,D=np.moveaxis(np.asarray(target),-1,0)
    c1,c2,c3,t0,t2,t3=np.moveaxis(np.asarray(shape),-1,0)
    n=np.asarray(n)
    n0,n1,n2=np.moveaxis(n[...,:3],-1,0)
    r0,r2,r3=t0/n0,t2/n1,t3/n2
    p1=(1.-n0)*c1*.01;p2=(n1-1.)*c2*.01;p3=(n2-n1)*c3*.01
    u12=r2+r3-p3*r2*r3;u22=1.-p3*r2
    u11=1.-p3*r3-p2*u12;u21=-p3-p2*u22
    v22=1.-p1*r0
    ok=(np.abs(B)>1.e-6)&(np.abs(u11*v22)>1.e-6)&(np.abs(A*D-B*C-1.)<1.e-8)
    if strict:require(np.all(ok),'invalid half matrix or factorization singularity')
    with np.errstate(divide='ignore',invalid='ignore'):
        v12=(B-u12*v22)/u11
        g=(v12-r0)/v22
        v11=1.-g*p1
        p0=(u11*v11-u12*p1-A)/B
        p4=(u21*v12+u22*v22-D)/B
        c0=100.*p0/(n0-1.);c4=100.*p4/(1.-n2)
    parts=[c0,c1,c2,c3,c4,t0,g,t2,t3,*np.moveaxis(n,-1,0)]
    h=np.stack(np.broadcast_arrays(*parts),axis=-1)
    return np.where(np.asarray(ok)[...,None],h,np.nan)

def allowed(h,right=False):
    k=np.abs(h[...,:5])
    return (np.all(np.isfinite(h),axis=-1)&np.all((k>=.1)&(k<=25.),axis=-1)&
            np.all((h[...,5:9]>=.1)&(h[...,5:9]<=np.array([20.,50.,20.,20.])),axis=-1)&
            (True if right else h[...,0]>0.))

def refit(h,n,power=.8,length=.4,shape_delta=0.,stiff=.035):
    """Finite glass substitution at fixed matrix. Soft power matching on the
    two inner high-contrast faces. The cemented face remains well-defined as
    the index contrast tends to zero. Re-solve for both end radii and gap.
    """
    n=np.asarray(n)
    old=h[...,9:12];new=n[...,:3]
    contrasts=lambda a:np.stack([1.-a[...,0],a[...,1]-1.,a[...,2]-a[...,1]],axis=-1)
    a,b=contrasts(old),contrasts(new)
    cur=h[...,1:4]*(1.+power*(a-b)*b/(b*b+stiff*stiff))
    thick=h[...,[5,7,8]]*(1.+length*(new/old-1.))
    return factor(matrix(h),np.concatenate([cur,thick],axis=-1)+shape_delta,n,False)
def catalog_planes(ids):
    d=np.asarray(ids)
    require(d.shape[-1]==3 and d.dtype.kind in 'iu' and d.min()>=0 and d.max()<len(catalog()[0]),'half indices')
    return catalog()[0][d].swapaxes(-1,-2).reshape(d.shape[:-1]+(9,))

