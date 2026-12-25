"""C18. Certified transfer of algebraic residuals to continuous optical moments.
All analytic inequalities are detailed in CONTINUOUS.md. No floating scalar
input is used by the checker, apart from decimal prescription labels.
"""
from spectral import *
from cone import constants

class Envelope:
    """Upper bounds on |P|, |dP|, |d^2 P| with respect to each grid angle."""
    def __init__(self,z):
        self.x=z
    @classmethod
    def constant(cls,v):return cls([abs(A(v))]+[A(0)]*6)
    @classmethod
    def variable(cls,j):
        x=[A(1)]+[A(0)]*6
        x[2*j+1]=x[2*j+2]=A(1)
        return cls(x)
    def __add__(self,r):
        if not isinstance(r,Envelope):r=self.constant(r)
        return Envelope([a+b for a,b in zip(self.x,r.x)])
    __radd__=__add__
    __sub__=__add__
    __rsub__=__add__
    def __mul__(self,r):
        if not isinstance(r,Envelope):r=self.constant(r)
        a,b=self.x,r.x
        v=[a[0]*b[0]]
        for j in (1,3,5):
            v.extend([a[0]*b[j]+b[0]*a[j],a[0]*b[j+1]+b[0]*a[j+1]+2*a[j]*b[j]])
        return Envelope(v)
    __rmul__=__mul__
    def sq(self):return self*self
    def interpolation(self,ms):
        return sum((A.pi()/m)**2*self.x[2*j+2]/8 for j,m in enumerate(ms))

def geometric_enclosure(data,k):
    nr,nu,nt=data['degree']
    mr,mu,mt=ms=data['mesh']
    must(2*mr>=6*nr and 2*mu>=3*(2*nu+2) and 2*mt>=3*(2*nt+2),'norming mesh')
    must(len(data['ranges'])==120 and data['grid_scale']==55,'ranges')
    must(data['constants']==constants(k,55).tolist(),'constants')
    denom=1<<55
    grid=[(A(l)/denom,A(h)/denom) for l,h in data['ranges']]
    v=[Envelope([A(t)/(1<<d) for t in row]) for d,row in zip(data['scales'],data['coefficient_bounds'])]
    Q=1+Envelope.variable(1).sq()
    bt=(1+Envelope.variable(2))*(k['beta']/2)
    U,V,W=Envelope.constant(0),bt*v[1],v[1]
    extra=[]
    for i,c in enumerate(k['c']):
        x,y,z,h,g,l,_=v[2+7*i:9+7*i]
        def ob(a,b,d):return d*(1+z*c)+(Q*a*x+b*y)*c
        extra.extend([Q*x.sq()+y.sq(),Q*h.sq()+g.sq(),ob(U,V,W),ob(h,g,l)])
        U,V,W=h,g,l
    lo={};hi={};mag={}
    for idx,env in list(enumerate(v))+list(enumerate(extra,96)):
        e=env.interpolation(ms)
        lo[idx]=(grid[idx][0]-e).lower()
        hi[idx]=(grid[idx][1]+e).upper()
        mag[idx]=max(-lo[idx],hi[idx])
    # Tensor product of three univariate Lobatto norming constants, each <=2.
    res={i:8*max(-grid[i][0],grid[i][1]) for i in range(48,96)}
    must(lo[1]>0 and lo[0]>A(21)/4 and hi[0]<6,'entry radius / speed bounds')
    return lo,hi,mag,res

def error_bound(data,k):
    lo,hi,mag,res=geometric_enclosure(data,k)
    eps=A('0.00001')
    tol=A('0.000001')
    zero=A(0)
    def march(extra):
        # e,dh,dz bound the 3D optical momentum, transverse intersection,
        # and vertex-axis sag errors at the previous surface.
        e=res[48]
        dh=dz=K=dg=Z=zero
        Wlow=A(1)
        out=[]
        for i,c in enumerate(k['c']):
            j=2+7*i;b=96+4*i;m=49+7*i
            R=hi[b].sqrt()
            if i==0:
                K=k['beta']
                a=res[m]+res[m+1]+extra
            else:
                a=dh+K*dz+(k['gaps'][i-1]+mag[j+2]+Z)*dg+(res[m]+res[m+1])/Wlow
            Z=mag[j+2]
            L=abs(c)*((R+a+K*eps)*K+Z+eps)
            must(L<1,'sag contraction')
            dz=(res[m+2]+abs(c)*(R+a)*a)/(1-L)
            dh=a+K*dz
            must(dz<eps and abs(c)*(Z+eps)<1,'front cap')
            dN=abs(c)*(dz+dh)
            ni,no=k['n'][i:i+2]
            b_in=lo[b+2]-e-(ni+1)*dN
            b_out=lo[b+3]-(no+1)*dN
            must(b_in>0 and b_out>0 and e<tol and res[m+6]<tol,'incidence orientation')
            tangent=e+mag[j+6]*dN+sum(res[m+a0] for a0 in (3,4,5))
            d2=b_out*b_out-res[m+6]-2*(no+1)*tangent-tangent*tangent
            must(d2>0,'transmitted root')
            e=no/d2.sqrt()*tangent+res[m+6]/b_out
            Wlow=lo[j+5]
            must(e<tol and Wlow>tol,'forward direction')
            K=(hi[b+1].sqrt()+tol)/(Wlow-tol)
            dg=(1+K)*e/(Wlow-tol)
            def sensor(dest,idx):
                return dh+K*dz+(dest+Z)*dg+(res[idx]+res[idx+1])/Wlow
            if i==3:stop_error=sensor(A(2),91)
            if i==5:image_error=sensor(k['gaps'][5],94)
            out.append(dict(sag_L=L,pos=dh,sag=dz,momentum=e,slope=dg,incoming=b_in,normal=b_out))
        return stop_error,image_error,out
    ds,di,info=march(zero)
    # At r=1 the true stop residual is small. Its rho derivative is >2.
    a=k['stop']
    must(a>1,'stop radius')
    dc=(res[93]+(2*(a+res[93])+ds)*ds)/2
    must(lo[0]-dc>A(21)/4 and hi[0]+dc<6,'rim tube')
    # Bound image in the thin shell, including potential extra real rays.
    _,shell,_=march(dc)
    R=mag[44]+mag[45]
    cap=hi[0]
    dF=(2*cap+dc)*dc
    dB=cap**2*di+dF*(R+shell)
    dG=cap**2*di*(2*R+di)+dF*(R+shell)**2
    return [dF,dB,dG],dict(Cmin=lo[0],Cmax=cap,image_size=R,max_residual=max(res.values()),
               stop_error=ds,rim_radius_error=dc,image_error=di,shell_image_error=shell,
               surfaces=info,errors=[dF,dB,dG])

def check_cone(k):
    boxes=0
    for i in range(3):
        h=read(FOLDER/'cone'/f"{k['name']}_{k['wave']}_{i}.json")
        must(h['status']==1 and h['nodes']==2*h['boxes']-1 and h['band']==i,'cone proof')
        must(h['dyadic_params']==constants(k,40).tolist() and h['scale']==40,'cone constants')
        if i==1:must(h['checked_edges'][5]>2*(1<<40),'rim derivative')
        boxes+=h['boxes']
    return boxes
def serial(data):
    if isinstance(data,dict):return {k:serial(v) for k,v in data.items()}
    if isinstance(data,(list,tuple)):return list(map(serial,data))
    if isinstance(data,A):return data.str(16)
    return data

def inspect(name,j):
    k=case(name,j)
    z=read(FOLDER/'mesh'/f'{name}_{j}.json')
    must(z['x']==k['x'] and z['wave']==j and z['name']==name,'prescription')
    boxes=check_cone(k)
    error,limits=error_bound(z,k)
    limits['boxes']=boxes
    return error,limits,z
if __name__=='__main__':
    path=FOLDER/'enclosures'
    guard=Guard(path)
    for i,name in enumerate(('reference','protected')):
        for j in range(3):
            e,v,_=inspect(name,j)
            print(name,j,'dC',float(v['rim_radius_error']),'image',float(v['image_error']),
                  'd moments',list(map(float,e)))
            save(path/f'{name}_{j}.json',serial(v))
            guard.tick(3*i+j+1,6,True)
