"""Exact E3 chord derivatives for a *fixed downstream ray* diagnostic.

The incoming ray at the E3/E4 interface is held fixed. Moving the entrance
surface changes the required incident ray in air. Only after reconstructing
E1 and E2 and re-tracing can this become a realizable design. The retained
phase and all other attenuation factors deliberately isolate the intensity
sensitivity and must not be used as competition results.
"""
import os,sys
import numpy as np
from collections import Counter
from time import process_time
from w5rest_momentum import initial,shoot,library,drain
from w5rest_trace import Kernel,normalized,physical_config
from w5rest_chart import Anchor,ROOT,N,ABS,put
from optical import pixels,path,para,wl

def chord(Q,V,n,c,t):
    # X=Q+t e_z-L V is on the front sphere X_z=c |X|^2/2.
    z=Q.copy();z[:,2]+=t
    b=V[:,2]-c*np.sum(z*V,axis=1)
    h=z[:,2]-.5*c*np.sum(z*z,axis=1)
    disc=b*b+2.*c*h
    if np.min(disc)<=0.:raise ArithmeticError('cap')
    cos=np.sqrt(disc)
    if np.min(b+cos)<=0.:raise ArithmeticError('back')
    L=2.*h/(b+cos)
    X=z-L[:,None]*V
    normal=-c*X;normal[:,2]+=1.
    dL=np.stack([-.5*np.sum(X*X,axis=1),normal[:,2]],axis=1)/cos[:,None]
    ca2=1.-n*n*(1.-disc)
    # Tangential Snell inversion at the entrance. Require a forward ray
    # in air and the physical cap. Track minimum values separately.
    forward=n*V[:,2]+(np.sqrt(np.maximum(0.,ca2))-n*cos)*normal[:,2]
    r=np.linalg.norm(X[:,:2],axis=1)
    dr=-np.sum(X[:,:2]*V[:,:2],axis=1)[:,None]*dL/np.maximum(1.e-12,r[:,None])
    return L,dL,r,dr,min(float(ca2.min()),float(normal[:,2].min()),float(L.min()),float(forward.min()))

def sensitivity(P,h,axis,lag):
    # h is the real logarithmic amplitude derivative for each control.
    A=P if axis==0 else P.T
    t=h if axis==0 else h.swapaxes(0,1)
    E=np.sum(abs(A)**2)
    dE=2.*((abs(A)**2)[...,None]*t).sum((0,1))
    def value(j):
        if j==0:return np.array([1.+0j,0.,0.])
        uv=A[:-j]*A[j:].conj()
        co=uv.sum()/E
        raw=(uv[...,None]*(t[:-j]+t[j:])).sum((0,1))
        return np.r_[co,(raw-co*dE)/E]
    k=int(np.floor(lag));f=lag-k
    return (1.-f)*value(k)+f*value(k+1)
def score(Z):
    z=Z[...,0];M=abs(z)
    dM=(Z[...,1:]*z.conj()[...,None]).real/np.maximum(M[...,None],1.e-12)
    d=-2.*np.mean((1.-M)[...,None]*dM,axis=(1,2))
    return np.mean((1.-M)**2,axis=(1,2)),d

def diagnostic(key='s4ash',grid='96'):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    data=Anchor(key);a=data.a;I=data.ids
    kernel=Kernel();drain()
    tic=process_time()
    s,j,R=physical_config(normalized(a,I,data),I,[3])
    E,mag,X=para(s,j)
    disk=int(grid)
    U,mask=pixels(disk)
    p=np.vstack((np.array([[0,0],[0,1],[0,-1],[1,0],[-1,0]],float),U))
    h=p*R
    stop=a[5]
    z=stop*np.sum(h*h,axis=1)/(1.+np.sqrt(1.-stop**2*np.sum(h*h,axis=1)))
    Q=np.column_stack([h,z])
    specs=[(0.,0.),(-1.e-6,0.),(1.e-6,0.),(0.,-1.e-5),(0.,1.e-5),
           (-.001,0.),(-.005,0.),(-.015,0.),(-.025,0.),(-.045,0.),
           (.005,0.),(0.,.10),(0.,.30),(.01,.20)]
    Z=np.zeros((len(specs),4,2,3),complex)
    profile=np.full((len(specs),3),np.inf)
    peaks=[None]*len(specs)
    check=[]
    for f,theta in enumerate([0.,10.,20.,30.]):
        for w in [1,0,2]:
            raw=kernel.beam(s,j,R,theta,w,p)
            rows=np.ascontiguousarray(initial(a,p,[theta])[0,w])
            alpha=np.zeros((8,3));alpha[2,:]=1.
            n=np.ascontiguousarray(N[I])
            out=np.empty((len(p),16));radii=np.zeros(16)
            code=library().maps(0,4,len(p),a.ctypes.data,n.ctypes.data,alpha.ctypes.data,
                                R,rows.ctypes.data,out.ctypes.data,radii.ctypes.data)
            assert code==0
            v=out[:,6:8]
            V=np.column_stack([v,np.sqrt(1.-np.sum(v*v,1))])
            if w==1:center=raw[0,:2]
            phase=np.exp(2j*np.pi*path(raw[5:],raw[0],X)/wl[w])
            lengths=(raw[1,3]-raw[2,3],raw[3,2]-raw[4,2])
            for l,(dc,dt) in enumerate(specs):
                try:
                    L,dL,r,dr,margin=chord(Q,V,n[2,w],a[4]+dc,a[20]+dt)
                except ArithmeticError:
                    profile[l,0]=-1.
                    continue
                if not l:check.append(float(np.max(abs(L-out[:,2]))))
                top=int(np.argmax(r))
                if peaks[l] is None or r[top]>peaks[l]['r']:
                    peaks[l]=dict(theta=theta,w=w,pupil=p[top].tolist(),r=float(r[top]),
                                  chord=float(L[top]),dr=dr[top].tolist(),dL=dL[top].tolist())
                amp=raw[5:,5]*np.exp(-.5*ABS[I[2],w]*(L[5:]-out[5:,2]))
                profile[l]=np.minimum(profile[l],[margin,float(np.min(L)),float(np.mean(amp*amp))])
                P=np.zeros((disk,disk),complex);P[mask]=phase*amp
                D=np.zeros((disk,disk,2));D[mask]=-.5*ABS[I[2],w]*dL[5:]
                for axis,du in enumerate(lengths):
                    lag=20.*wl[w]*(disk-1.)/abs(du)
                    o=sensitivity(P,D,axis,lag)
                    if du>0:o=o.conj()
                    Z[l,f,axis]+=o*np.exp(-2j*np.pi*20.*(raw[0,1-axis]-center[1-axis]))/3.
    S,G=score(Z)
    observed=np.array([(S[2]-S[1])/2.e-6,(S[4]-S[3])/2.e-5])
    assert max(check)<1.e-9
    assert np.max(abs(G[0]-observed))<2.e-8,(G[0],observed)
    results=[]
    for l,(dc,dt) in enumerate(specs):
        v=peaks[l]
        Rall=max(v['r'],data.fixed[7])
        cap=abs(stop)*Rall
        results.append(dict(dc=dc,dt=dt,conditional_score=float(S[l]),derivatives=G[l].tolist(),
              peak=v,cap=cap,min_travel=float(profile[l,1]),min_condition=float(profile[l,0]),
              Tmin=float(profile[l,2]),sphere_nominal=bool(cap<1.)))
    cnt=kernel.drain();cnt.update(drain())
    doc=dict(anchor=key,disk=disk,diagnostic='fixed downstream states and phases, only E3 chord attenuation changes',
             finite_difference=observed.tolist(),sensitivity=G[0].tolist(),max_chord_error=max(check),
             specs=results,cost=process_time()-tic,rays=cnt)
    put(ROOT/(key+'_chord'+str(disk)+'.json'),doc)
    print('sensitivity',G[0],observed,results[0],doc['cost'],flush=True)
if __name__=='__main__':diagnostic(*sys.argv[1:])
