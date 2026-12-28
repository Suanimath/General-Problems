"""Invert the F,d,C paraxial powers at an adjacent pair of refracting surfaces.

The unknown air gap and the two surface powers are determined by three
linearly independent dispersion equations. No concentric-shell hypothesis.
Compensating the outer two thicknesses keeps the whole block's d-line
matrix unchanged, with the outer surface powers fixed.
"""
from q4_tune import *
def identity(x,g,k):
    j=k//2
    n,m=g[j:j+2]
    z=unpack(x)[0]
    P=(1.-n)*z[k]*.01;Q=(m-1.)*z[k+1]*.01
    t=z[12+k]
    power=P+Q-t*P*Q
    da=z[11+k]/n[1]+t*Q[1]/power[1];db=z[13+k]/m[1]+t*P[1]/power[1]
    return power,da,db
def invert(x,g,k,A,B):
    f,da,db=identity(x,g,k)
    h0=(A-1.)/(A[:,1:2]-1.)
    h1=(B-1.)/(B[:,1:2]-1.)
    p=h0*(1.-h1);q=h1*(1.-h0);r=f-f[1]*h0*h1
    det=p[:,0]*q[:,2]-p[:,2]*q[:,0]
    ok=np.abs(det)>2.e-14
    inv=1./np.where(ok,det,1.)
    P=(r[:,0]*q[:,2]-r[:,2]*q[:,0])*inv
    Q=(p[:,0]*r[:,2]-p[:,2]*r[:,0])*inv
    ok&=np.abs(P*Q)>1.e-11
    t=(P+Q-f[1])/np.where(ok,P*Q,1.)
    l=da-t*Q/f[1];r=db-t*P/f[1]
    return ok,P,Q,t,l,r
def card(X,k):
    # Independent direct multiplication in all three wavelengths.
    z,g=unpack(X)
    A,B,C,D=1.,0.,0.,1.
    for i in range(k-1,k+3):
        n=g[:,i//2]
        p=z[:,i,None]*.01*(n-1)*(-1)**i
        C=C-p*A;D=D-p*B
        if i<k+2:
            t=z[:,i+12,None]/(n if i%2==0 else 1.)
            A=A+C*t;B=B+D*t
    return np.stack([A,B,C,D],axis=-1)
def rank(x,g,k,X,I,radii):
    n=len(X)
    Z,G1=unpack(X);z=unpack(x)[0]
    target=card(x[None],k)[0];mats=card(X,k)
    e=np.max(abs(mats[:,1]-target[1]),axis=1)
    ref=identity(x,g,k)[0]
    p=(1-G1[:,k//2])*Z[:,k,None]*.01
    q=(G1[:,k//2+1]-1)*Z[:,k+1,None]*.01
    f=p+q-Z[:,12+k,None]*p*q
    errors=np.max(abs(f-ref),axis=1)
    assert np.max(e)<1.e-8 and np.max(errors)<1.e-10
    # Weight the full three-line transfer, Petzval sum and geometry separately.
    r0=1./g[:,1]
    r1=1./G1[:,:,1]
    pet=((X[:,:12:2]-X[:,1:12:2])*r1).sum(1)-((x[:12:2]-x[1:12:2])*r0).sum()
    dist=np.linalg.norm((X[:,:25]-x[:25])*metric[:25],axis=1)
    dt=(Z[:,12:23]-z[12:23]).sum(1)
    mismatch=(mats-target[None]) * np.array([22.,1.,720.,18.])
    b=np.linalg.norm(mismatch.reshape(n,-1),axis=1)
    surf=np.arange(k-1,k+3)
    c=.01*Z[:,surf]
    bad=np.maximum(np.abs(c*radii[None,surf])-.98,0.).sum(1)
    # Only soft rank signals. The direct ray optimization enforces physical slack.
    quality=(b+.06*abs(pet)+.0004*abs(dt)+.0003*dist+.025*bad)
    return np.column_stack((quality,b,pet,dist,dt,bad,e,errors))
def block(anchor,k,cap):
    a=np.load('models/'+anchor+'.npz');x=a['x'];i=a['i']
    z,g=unpack(x)
    d=read('models/'+anchor+'.json')
    F=CPU(d,14);F(x,1,5)
    scale=F.S[44];radii=np.sqrt(F.rad.max(1))/scale
    radii=np.repeat(radii.reshape(-1,2).max(1),2)
    slots=k//2;power,da,db=identity(x,g,k)
    batch=[];ids=[];scores=[];counts=np.zeros(5,dtype=np.int64)
    for start in range(0,len(catalogue),40):
        l=np.repeat(catalogue[start:start+40],len(catalogue))
        r=np.tile(catalogue,len(catalogue[start:start+40]))
        A=G[l];B=G[r]
        ok,P,Q,t,left,right=invert(x,g,k,A,B)
        counts[0]+=len(A);counts[1]+=int(ok.sum())
        ok&=(t>=0.)&(t<42.)&(left*A[:,1]*scale>=1.25)&(right*B[:,1]*scale>=1.25)
        counts[2]+=int(ok.sum())
        c0=P/(1.-A[:,1]);c1=Q/(B[:,1]-1.)
        ok&=(abs(c0)*radii[k]<1.2)&(abs(c1)*radii[k+1]<1.2)
        counts[3]+=int(ok.sum())
        j=np.flatnonzero(ok)
        if not len(j):continue
        X=np.tile(x,(len(j),1));I=np.tile(i,(len(j),1))
        X[:,k]=-P[j]/.0065;X[:,k+1]=Q[j]/.0065
        X[:,11+k]=left[j]*1.65;X[:,12+k]=t[j];X[:,13+k]=right[j]*1.65
        I[:,slots]=l[j];I[:,slots+1]=r[j]
        X[:,25:]=h[I].reshape(-1,18)
        sc=rank(x,g,k,X,I,radii)
        ids.append(I);batch.append(X);scores.append(sc)
    X=np.vstack(batch);I=np.vstack(ids);C=np.vstack(scores)
    j=np.where((I==i).all(1))[0]
    if len(j):print('origin',k,'error',np.max(abs(X[j[0]]-x)))
    # Preserve distinct trade-offs, including high- and low-index flips.
    best=C[:,0].argsort()[:cap//2]
    order=[best,C[:,1].argsort()[:cap//10],C[:,3].argsort()[:cap//10],
            (np.abs(C[:,2])+.0005*C[:,3]).argsort()[:cap//10],
            (C[:,0]+.005*C[:,3]+.04*C[:,5]).argsort()[:cap//10]]
    flip=(G[I[:,slots],1]-G[I[:,slots+1],1])*(g[slots,1]-g[slots+1,1])<0.
    u=np.flatnonzero(flip)
    order.append(u[C[u,0].argsort()[:cap//10]])
    keep=np.unique(np.concatenate(order))
    keep=keep[np.argsort(C[keep,0])]
    counts[4]=len(keep)
    print(k,'counts',counts,'reversed',int(flip.sum()),'max matrix',float(C[:,6].max()),'max colour',float(C[:,7].max()),flush=True)
    return X[keep],I[keep],C[keep],counts
def run(label,anchor='q4loc11',cap='700',gaps='13579'):
    table={};tot=0
    for k in map(int,gaps):
        x,i,c,n=block(anchor,k,int(cap))
        table['x'+str(k)]=x;table['I'+str(k)]=i;table['q'+str(k)]=c;table['n'+str(k)]=n
        tot+=len(i)
    print('kept',tot)
    np.savez_compressed('models/'+label+'.npz',anchor=anchor,**table)
if __name__=='__main__':run(*sys.argv[1:])
