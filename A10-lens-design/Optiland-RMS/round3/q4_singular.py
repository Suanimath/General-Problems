"""Handle rank-one F,d,C dispersion systems.

The d-line power stays exact. For a rank-one coefficient matrix the F
and C equations are compatible only in special cases. Store their
explicit residual for every proposed point on the bending family.
"""
from q4_spectral import *
def candidates(name,k,cap=144):
    a=np.load('models/'+name+'.npz')
    x=a['x'];i=a['i'];z,g=unpack(x);b=k//2
    F=CPU(read('models/'+name+'.json'),14);F(x,1,5)
    scale=F.S[44]
    r=np.sqrt(F.rad.max(1))/scale
    r=np.repeat(r.reshape(6,2).max(1),2)
    f,da,db=identity(x,g,k)
    M=(G[catalogue]-1.)/(G[catalogue,1:2]-1.)
    p=M[:,0,None]*(1.-M[None,:,0]);q=(1.-M[:,0,None])*M[None,:,0]
    h2=M[:,2,None]*(1.-M[None,:,2]);r2=(1.-M[:,2,None])*M[None,:,2]
    ix,jx=np.where(abs(p*r2-q*h2)<=2.e-14)
    T=np.stack([p[ix,jx],q[ix,jx],h2[ix,jx],r2[ix,jx]],axis=1).reshape(-1,2,2)
    v=f-M[ix]*M[jx]*f[1]
    v=v[:,[0,2]]
    L,s,R=np.linalg.svd(T)
    alpha=(L[:,:,0]*v).sum(1)/s[:,0]
    center=R[:,0]*alpha[:,None];null=R[:,1]
    value=(1.-g[b,1])*z[k]*.01
    span=np.unique(np.r_[np.linspace(-.11,.11,145),value+np.linspace(-.009,.009,37),value])
    P=np.tile(span,(len(T),1))
    Q=center[:,1,None]+(P-center[:,0,None])*null[:,1,None]/null[:,0,None]
    mask=abs(P*Q)>1.e-11
    t=(P+Q-f[1])/np.where(mask,P*Q,1.)
    A=catalogue[ix];B=catalogue[jx]
    nl=G[A,1,None];nr=G[B,1,None]
    left=da-t*Q/f[1];right=db-t*P/f[1]
    mask&=(t>=0.)&(t<42.)&(nl*left*scale>=1.25)&(nr*right*scale>=1.25)
    mask&=(abs(P/(1.-nl))*r[k]<1.2)&(abs(Q/(nr-1.))*r[k+1]<1.2)
    j,m=np.where(mask)
    counts=[len(ix),len(mask.ravel()),len(j)]
    if not len(j):return np.empty((0,43)),np.empty((0,6),int),[],counts
    X=np.tile(x,(len(j),1));I=np.tile(i,(len(j),1))
    I[:,b]=A[j];I[:,b+1]=B[j]
    X[:,k]=-P[j,m]/.0065;X[:,k+1]=Q[j,m]/.0065
    X[:,11+k]=left[j,m]*1.65;X[:,12+k]=t[j,m];X[:,13+k]=right[j,m]*1.65
    X[:,25:]=h[I].reshape(-1,18)
    target=card(x[None],k)[0];mats=card(X,k)
    err=np.abs(mats[:,1]-target[1]).max(axis=1)
    assert err.max()<1.e-8
    power=P[j,m,None]*M[ix[j]]+Q[j,m,None]*M[jx[j]]-t[j,m,None]*(P[j,m]*Q[j,m])[:,None]*M[ix[j]]*M[jx[j]]
    diff=np.max(abs(power-f),axis=1)
    dist=np.linalg.norm((X[:,:25]-x[:25])*metric[:25],axis=1)
    cost=np.linalg.norm(((mats-target)*np.array([22.,1.,720.,18.])).reshape(len(I),-1),axis=1)
    score=cost+400*diff+.0015*dist
    exact=np.where(diff<1.e-11)[0]
    order=list(exact);seen=set()
    for v in score.argsort():
        code=tuple(I[v])
        if code in seen:continue
        seen.add(code);order.append(v)
        if len(seen)>=cap:break
    take=np.unique(np.r_[order,score.argsort()[:cap//2],diff.argsort()[:cap//3]])
    take=take[score[take].argsort()]
    return X[take],I[take],np.c_[diff[take],score[take],err[take]],counts+[len(exact),len(take)]
def run(label,name='q4loc10',cap='88'):
    out={};meta={}
    for k in (1,3,5,7,9):
        X,I,S,n=candidates(name,k,int(cap))
        print(name,k,n,'min',float(min(S[:,0]))if len(S)else None)
        if len(I):
            out['x'+str(k)]=X;out['I'+str(k)]=I;out['scores'+str(k)]=S
        meta[str(k)]=n
    np.savez_compressed('models/'+label+'.npz',anchor=name,**out)
    save('runs/'+label+'.json',meta)
if __name__=='__main__':run(*sys.argv[1:])
