"""Pair the two separate material-and-thickness response curves through
a prescribed gap transfer. Exact small-aperture model in physical units.

Parameter h=t1/n, k=t2/m. The tangent-entrance-stop frame at the third
vertex is M=(B,b; u,v). The other free parameter, z, is the d-line axial
power after the third refraction. Each arm of a Cartesian product may
vary its own glass, thickness and two curvatures.
"""
from d5_action import *
import math
from d5_stationary import pools
colors=np.array([[1.,0.,-1.],[1.,-2.,1.]])/np.sqrt([[2.],[6.]])
coef=50.*np.sqrt([R**6/36,2*R**4*T1/3,.5*R**2*TV,.125*R**2*T2,R**2/6.,R**2/6.,T1/3.,T1/3.])
def scorevec(h,u,v,t=0.,beta=1.):
    S,C,D,E,H=h.T
    P=D-.5*E;co=C-t*S;Q=E-4*t*C+2*t*t*S
    return coef*np.column_stack([S,co,P+Q,Q,beta*u@colors.T,beta*(v-u*np.asarray(t)[...,None])@colors.T])
def coordinates(x,i,alt=10,delta=None):
    x=np.atleast_2d(x)
    h,u,v,p,*_=moments(x,i)
    if alt in (0,10):return scorevec(h,u,v)
    return scorevec(h,u,v,shift(p,x,alt))
@lru_cache(None)
def modes(n=7,m=14,sign=1):
    p=nodes(n,m)
    q=p[None,None,:,:2]*(R*sign);s=np.zeros((3,1,1,2))
    s[:,0,0,1]=np.sin(np.arange(3)*np.pi/120)
    dot=lambda x,y:np.sum(x*y,axis=-1,keepdims=True)
    rs=dot(q,q);T=dot(s,s);w=np.sqrt(p[:,2])[None,None,:,None]/.06
    target=(3,3,len(p),2)
    basis=[q*(rs-2*R**2/3), (rs-R*R)*s+2*dot(q,s)*q, (T-T1)*q,dot(q,s)*s-.5*T*q]
    basis+=[d*a[None,:,None,None]for d in (q,s)for a in colors]
    B=np.array([(np.broadcast_to(d,target)*w).ravel()for d in basis])
    B=B/np.linalg.norm(B,axis=1,keepdims=True)
    assert np.max(abs(B@B.T-np.eye(8)))<2.e-12
    return B
def projection(x,i,s,E=1.,n=7,m=14):
    r,g,q=ray(x,i,s,E,1.,n,m)
    _,_,_,_,pre=optical(x,i)
    if s in [10,0]:h=1.
    elif s==4:h=pre[0,1,0]*(1.-x[7])+pre[0,2,0]*x[7]
    else:h=pre[0,3 if s==11 else s,0]
    return modes(n,m,1 if h>=0. else -1)@r,r@r,float(g.min())
def frame(x,i):
    x=np.atleast_2d(x);c,d,n,L,pre=optical(x,i)
    M=pre[:,2]
    z=pre[:,3,2]
    return np.column_stack([M,x[:,8]+100.,z]),d[:,0]/n[:,1],d[:,2]/n[:,3]
def join(M,h,k,i):
    t=np.asarray(i);n,m=G[t,1].T
    B,b,u,v,f,z=np.asarray(M).T
    H=(1.+u*h)/v
    c2=(v-1.)/((n-1.)*h)
    c1=(c2-u/(n-1.))/v
    c3=(u-z)/((m-1.)*B)
    gap=(b-h)/v
    a=np.broadcast_arrays(c1*100.,c2*100.,c3*100.,n*h/10.,gap/10.,m*k/10.,0.,.5,f-100.)
    return np.column_stack(a)
def beams(M,h,k,i):
    return coordinates(join(M,h,k,i),i)
def fitpowers(Mat,ref,other,i):
    # L(a)=sum L_j a^j / a^3; R(b)=sum R_j b^j/(B+zk0*b).
    # Interpolate at known positive coordinates of the two arms.
    t=np.array([.58,.8,1.,1.31,1.63]);w=np.array([.62,1.,1.38])
    base=beams(Mat,ref,other,i)
    B,_,_,_,_,z=Mat
    L=np.linalg.solve(t[:,None]**np.arange(5),t[:,None]**3*beams(Mat,t*ref,other,np.tile(i,(5,1))))
    Y=beams(Mat,ref,w*other,np.tile(i,(3,1)))-base
    P=np.linalg.solve(w[:,None]**np.arange(3),Y*(B+z*other*w[:,None]))
    return L,P
def evaluate5(L,P,M,other,a,b):
    return np.array(a)[:,None]**np.arange(-3,2)@L+np.array(b)[:,None]**np.arange(3)@P/(M[0]+M[5]*other*np.array(b)[:,None])
def trial(tag='d5_weld'):
    rng=np.random.default_rng(510494)
    tic=time.monotonic()
    x0,i0,s0=load('d5_bestApex')
    x,i,_,_=pools();M,h,k=frame(x,i)
    take=np.flatnonzero((abs(M[:,3])>.2)&(h>1.2)&(k>1.2)&(M[:,0]>.25)&(M[:,0]<4.)&
                  (abs(M[:,5]*k)<.6*M[:,0]))
    take=rng.choice(take,min(len(take),512),replace=False)
    x,i,M,h,k=x[take],i[take],M[take],h[take],k[take]
    rep=join(M,h,k,i);roundtrip=np.max(abs(x[:,:6]-rep[:,:6]),axis=0)
    h1=h*rng.uniform(.9,1.12,len(M));k1=k*rng.uniform(.89,1.11,len(M))
    alt=rng.choice(unique,i.shape)
    ix=np.column_stack([alt[:,0],i[:,1]]);iy=np.column_stack([i[:,0],alt[:,1]])
    p0=beams(M,h,k,i)
    p1=beams(M,h1,k,ix)
    p2=beams(M,h,k1,iy)
    p3=beams(M,h1,k1,alt)
    mix=np.linalg.norm(p3-p1-p2+p0,axis=1)
    radius=np.stack([np.linalg.norm(q,axis=1)for q in (p0,p1,p2,p3)])
    print('roundtrip',roundtrip,'mix absolute',mix.max(),'relative',max(mix/np.maximum(.01,radius.max(0))),flush=True)
    ratio=[];terms=[]
    for j in range(0,len(M),5):
        L,P=fitpowers(M[j],h[j],k[j],i[j])
        a,b=rng.uniform(.55,1.48,(2,12))
        y=beams(M[j],h[j]*a,k[j]*b,np.tile(i[j],(12,1)))
        v=evaluate5(L,P,M[j],k[j],a,b)
        ratio.extend(np.linalg.norm(v-y,axis=1)/np.maximum(.01,np.linalg.norm(y,axis=1)))
        for slot in [10 if x[j,0]>=0. else 0,1,2,3,4]:
            try:z,r,g=projection(x[j],i[j],slot,0.,3,5)
            except ArithmeticError:continue
            w=coordinates(x[j],i[j],slot)[0]
            terms.append([np.linalg.norm(w-z)/max(.01,np.linalg.norm(z)),abs(w@w-r)/max(.001,r)])
    print('curve',len(ratio),max(ratio),'modal',len(terms),np.max(terms,axis=0))
    info=dict(checks=len(take),source='pools',seed=510494,roundtrip=roundtrip.tolist(),
              interaction_max=float(mix.max()),relative_max=float(max(mix/np.maximum(.01,radius.max(0)))),
              rational_curve_count=len(ratio),rational_max=float(max(ratio)),angular_count=len(terms),angular_max=np.max(terms,axis=0).tolist())
    base=coordinates(x0,i0)[0];values=[]
    for e in [0.,.25,.5,.75,1.,1.25]:
        a,b,g=projection(x0,i0,s0,e,12,24)
        values.append(dict(E=e,projection=a.tolist(),cost=float(b),orthogonal=float(b-a@a),bias=float((a-base)@(a-base))))
    info.update(base=base.tolist(),anchor=values,elapsed=time.monotonic()-tic)
    Path('runs/'+tag+'.json').write_text(json.dumps(info,indent=1)+'\n')
    assert max(max(ratio),np.max(terms),np.max(roundtrip))<1.e-7
if __name__=='__main__':trial(*sys.argv[1:])

