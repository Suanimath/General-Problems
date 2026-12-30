"""Full sixteenth-order surface system via two inverse principal blocks.

The actual system has 15 physical surfaces, of which E3/E4 is shared and
coincides with the stop. The algebra uses two coincident air-reference
coordinates there, for a 16-slot representation. The determinant-one
change of stop coordinates is a design parameter, never a change in ray
or aperture scoring. All transfers at other wavelengths must be traced.
"""
from pathlib import Path
import sys,os
import numpy as np
from w5rest_chart import N,ABS,Anchor,ROOT,VALID,put
from w5rest_generator import spectrum
from w5rest_trace import normalized,physical_config,Kernel
from w5rest_momentum import shoot,Basis,drain
from w5rest_solver import partition
def inverse(m):
    return np.stack([m[...,1,1],-m[...,0,1],-m[...,1,0],m[...,0,0]],-1).reshape(m.shape)
def matrix(a,index,start,end,pre=False,post=False):
    """At a vertex the input is just before refraction. Initial air rail
    is included only when pre=True. End just after refraction unless post.
    """
    A=np.ones_like(index[...,0]);D=A.copy();C=np.zeros_like(A)
    B=a[...,15+start] if pre else C.copy()
    for j in range(start,end):
        n=index[...,j//2]
        p=a[...,j]*(n-1.)*(1.-2*(j%2))
        C=C-p*A;D=D-p*B
        if j!=end-1 or post:
            g=a[...,16+j]/(n if not j%2 else 1.)
            A=A+C*g;B=B+D*g
    return np.stack([A,B,C,D],-1).reshape(A.shape+(2,2))

class Factor:
    """25 free controls with the original d-line ABCD, BFD, track and F/#.

    Stop transfer H controls scale, pupil translation and power. The
    external surfaces E1 and E6-E8 are free. Interior E2-E5 use two
    2x2 determinant-one targets and are solved exactly. Variation scales
    are applied to physical curvatures (1/mm), thicknesses (mm) and H.
    """
    external=np.r_[0,1,16,17,10:16,25:31]
    # Control coordinates: E3 front, E5 front, thickness E3/E5, shared
    # stop curvature, power shear, magnification, translation, stop shift,
    # then the 16 external values.
    scales=np.r_[.008,.012,.22,.22,.008,.003,.024,.55,.35,
                  .003,.003,.22,.45,.006,.006,.005,.007,.007,.007,
                  .10,.32,.42,.26,.44,.20]
    assert len(external)==16 and len(scales)==25
    def __init__(self,data):
        self.data=data;self.a=data.a
        n=N[data.ids,1]
        self.front=matrix(data.a,n,0,6)
        self.rear=matrix(data.a,n,6,16)
        self.target=self.rear@self.front
        self.length=sum(data.a[16:31])
        self.left=sum(data.a[16:21])
        self.x0=np.r_[data.a[[4,8,20,24,5]],0.,1.,0.,0.,data.a[self.external]]
    def produce(self,x,ids,indices=None,contacts=(3,)):
        y=self.x0+self.scales*x
        nd=N[ids,1] if indices is None else indices
        shape=np.broadcast_shapes(nd.shape[:-1],y.shape[:-1])
        y=np.broadcast_to(y,(*shape,25))
        nd=np.broadcast_to(nd,(*shape,8))
        a=np.broadcast_to(self.a,(*shape,len(self.a))).astype(np.result_type(y,nd),copy=True)
        a[...,self.external]=y[...,9:]
        assert 3 in contacts
        # External contact candidates. For E1--2 and E5--6 the outer
        # zero-power surface is eliminated analytically below.
        if 1 in contacts:a[...,1]=a[...,17]=0.
        if 5 in contacts:a[...,10]=a[...,25]=0.
        for j in (6,7):
            if j in contacts:
                a[...,2*j]=a[...,2*j-1]
                a[...,15+2*j]=0.
        k,chi,mag,shift,rail=np.moveaxis(y[...,4:9],-1,0)
        a[...,5]=a[...,6]=k
        a[...,4],a[...,8],a[...,20],a[...,24]=np.moveaxis(y[...,:4],-1,0)
        h=np.stack([mag,shift,chi,(1.+shift*chi)/mag],-1).reshape(*shape,2,2)
        H=matrix(a,nd,0,2,post=True)
        Q=matrix(a,nd,10,16,pre=True)
        FL=h@self.front;FR=self.rear@inverse(h)
        L=FL@inverse(H)
        R=inverse(Q)@FR
        T=self.left+rail-a[...,16]-a[...,17]
        # E2 and E3. For the prescribed E3 entrance curvature, solve air
        # thickness analytically. The virtual E3 rear face is fixed to k.
        A,B,D=L[...,0,0],L[...,0,1],L[...,1,1]
        n,m=nd[...,1],nd[...,2]
        s=a[...,20];v=s/m
        q=(m-1.)*a[...,4]
        d=D+B*(1.-m)*k
        if 2 in contacts:
            # B=u+v*d. D fixes the sum of the two coincident powers.
            s=(B-T/n)/(d/m-1./n)
            t=T-s;u=t/n;v=s/m;g=0.
            a[...,20]=s
            a[...,4]=(1.-d)/(u*(m-n))
            p=(1.-n)*a[...,4];q=(m-1.)*a[...,4]
        else:
            J=B-v*d
            g=(J-(T-s)/n)/(J*q+d-1./n)
            t=T-s-g;u=t/n
            p=(1.-(g+u)*q-d)/(u*(1.-g*q))
        lhs=(1.-(g+v)*p-v*q+g*v*p*q-A)/B
        if 1 in contacts:a[...,1]=a[...,2]=lhs/(n-nd[...,0])
        else:a[...,2]=lhs/(n-1.)
        a[...,3]=a[...,4] if 2 in contacts else p/(1.-n)
        a[...,18]=t;a[...,19]=g
        T=self.length-self.left-rail-a[...,25:31].sum(-1)
        # E4 and E5. The virtual E4 front face has exactly curvature k.
        A,B,D=R[...,0,0],R[...,0,1],R[...,1,1]
        n,m=nd[...,3],nd[...,4]
        s=a[...,24];v=s/m
        q=(m-1.)*a[...,8]
        z=A+B*(n-1.)*k
        if 4 in contacts:
            s=(B-z*T/n)/(1./m-z/n)
            t=T-s;u=t/n;v=s/m;g=0.
            a[...,24]=s
            a[...,8]=(1.-z)/(v*(m-n))
            p=(1.-n)*a[...,8];q=(m-1.)*a[...,8]
        else:
            g=(B-z*(T-s)/n-v)/(1.-z/n-q*v)
            t=T-s-g;u=t/n
            p=(1.-v*q-z)/(g+v-v*g*q)
        a[...,7]=a[...,8] if 4 in contacts else p/(1.-n)
        rhs=(1.-u*p-(g+u)*q+u*g*p*q-D)/B
        if 5 in contacts:a[...,9]=a[...,10]=rhs/(nd[...,5]-m)
        else:a[...,9]=rhs/(1.-m)
        a[...,22]=t;a[...,23]=g
        a[...,35:37]=FL[...,0,:]
        a[...,32]=self.a[32]*FL[...,0,0]/self.front[0,0]
        return a
    def invert(self,a,I):
        h=matrix(a,N[I,1],0,6)@inverse(self.front)
        y=np.r_[a[[4,8,20,24,5]],h[1,0],h[0,0],h[0,1],sum(a[16:21])-self.left,a[self.external]]
        return (y-self.x0)/self.scales
    def station(self,x,I,contacts=(3,)):
        a=self.produce(x,I,contacts=contacts)
        v=self.produce(x+np.eye(25)*1.e-24j,I,contacts=contacts)
        return a,v.imag.T*1.e24

def validate(key='s4ash'):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    data=Anchor(key);f=Factor(data)
    origin,J=f.station(np.zeros(25),data.ids)
    assert np.max(abs(origin-data.a))<2.e-12
    rng=np.random.default_rng(6221)
    x=rng.normal(size=(1024,25))*.08
    ids=np.broadcast_to(data.ids,(len(x),8)).copy()
    for j in range(8):
        group=np.arange(j,len(x),8)
        avail=VALID[abs(N[VALID,1]-N[data.ids[j],1])<.04]
        ids[group,j]=rng.choice(avail,size=len(group))
    a=f.produce(x,ids)
    M=matrix(a,N[ids,1],0,16)
    tau=a[:,16:32].sum(1)
    imax=float(abs(M-f.target).max())
    tmax=float(abs(tau-sum(data.a[16:32])).max())
    back=np.array([f.invert(row,I)for row,I in zip(a,ids)])
    xerr=float(abs(back-x).max())
    assert imax<1.e-9 and tmax<1.e-9 and xerr<1.e-9
    # Chart regularity at the actual glass pair. Exclude derived gauge and
    # pupil values from rank: only physical surface and thickness variables.
    H=J[:31]
    s=np.linalg.svd(H,compute_uv=False)
    assert s[-1]>1.e-7
    d=rng.normal(size=25)
    e=2.e-6
    h=(f.produce(e*d,data.ids)-f.produce(-e*d,data.ids))/(2.*e)
    assert np.max(abs(h-J@d))<3.e-7
    out=dict(records=len(x),matrix_max=imax,length_max=tmax,parameter_recovery=xerr,
          rank=int(np.linalg.matrix_rank(H)),spectrum=s.tolist(),derivative_max=float(abs(h-J@d).max()),
          origin_max=float(abs(origin-data.a).max()))
    out['contacts']=[]
    for contacts in ((1,3),(2,3),(3,4),(3,5),(3,6),(3,7),(3,5,7),(3,4,5),(1,2,3)):
        q=f.produce(x[:128],data.ids,contacts=contacts)
        t=matrix(q,np.broadcast_to(N[data.ids,1],(len(q),8)),0,16)
        e=float(np.max(abs(t-f.target)))
        assert e<2.e-8,(contacts,e)
        for j in contacts:
            assert np.all(q[:,2*j]==q[:,2*j-1]) and np.all(q[:,15+2*j]==0.)
        q0,J0=f.station(np.zeros(25),data.ids,contacts)
        rank=int(np.linalg.matrix_rank(J0[:31]))
        assert rank==25-2*(len(contacts)-1),(contacts,rank)
        out['contacts'].append(dict(contacts=contacts,rank=rank,matrix_max=e))
    put(ROOT/(key+'_factor.json'),out)
    print({k:v for k,v in out.items() if k!='spectrum'},flush=True)
if __name__=='__main__':validate(*sys.argv[1:])
