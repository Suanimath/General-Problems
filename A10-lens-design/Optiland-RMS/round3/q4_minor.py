"""A global quadratic minorant of the positive residual quartic.

Write P(d)=||r+Jd+K m2(d)||² with all degree-two monomials m2.
Choose B with <B d,K m2>=<J d,K m2> as a polynomial identity.
Then P(d)-||B d+K m2||² is quadratic. Minimize the Frobenius
norm of B in an optical trust metric to reduce the loss of curvature.
"""
from q4_tensor import *
from scipy.linalg import lstsq
def loss(u,tau=0.):
    Q=u['Q'];L=Q[:,1:19];K=Q[:,19:]
    ranks={p:j for j,p in enumerate(itertools.combinations_with_replacement(range(18),2))}
    mon=list(itertools.combinations_with_replacement(range(18),3))
    n=len(mon)
    A=np.zeros((n,18,len(Q)))
    for row,t in enumerate(mon):
        for i in set(t):
            other=list(t);other.remove(i)
            A[row,i]=K[:,ranks[tuple(other)]]
    b=A.reshape(n,-1)@L.T.ravel()
    # For z on a trust ellipsoid, d=G^(-1/2) z. Minimize ||B G^(-1/2)||.
    P=np.linalg.cholesky(np.eye(18)+tau*u['M'][:23].T@u['M'][:23])
    X=(A.transpose(0,2,1)@P).reshape(n,-1)
    scales=np.linalg.norm(X,axis=1)
    y,_,rank,s=lstsq(X/scales[:,None],b/scales,cond=1.e-13,lapack_driver='gelsy')
    B=y.reshape(len(Q),18)@P.T
    error=2*np.linalg.norm(b-A.reshape(n,-1)@B.T.ravel())
    print('rank',rank,n,'material residual',error,'response norm',np.linalg.norm(L),'loss',np.linalg.norm(B))
    return B,error
def minor(u,B,err,rm):
    A=u['Q'];r=A[:,0];L=A[:,1:19]
    R=np.column_stack([L,r])
    Q=R.T@R
    c=2*r@A[:,19:]
    Q[tri]+=c*.5;Q[(tri[1],tri[0])]+=c*.5
    Q[:18,:18]-=B.T@B
    Q[-1,-1]-=err*rm**3
    M=np.c_[u['M'],np.zeros(41)]
    return dict(M=M,Q=Q)
def example(label='q4low',model='q4curv',weights='0,.03,1'):
    u=dict(np.load('models/'+model+'.npz'))
    a=dict(np.load('models/'+str(u['anchor'])+'.npz'))
    rng=np.random.default_rng(123)
    test=rng.normal(size=(5000,18));test/=np.linalg.norm(test,axis=1)[:,None]
    v=np.c_[test,np.ones(len(test))]
    phi=np.column_stack((np.ones(len(test)),test,features(test)))
    val=((phi@u['Q'].T)**2).sum(1)
    for k,tau in enumerate(map(float,weights.split(','))):
        B,err=loss(u,tau)
        s=minor(u,B,err,1.)
        low=((v@s['Q'])*v).sum(1)
        diff=test@B.T+features(test)@u['Q'][:,19:].T
        delta=val-low-(diff*diff).sum(1)
        assert np.max(abs(delta))<2*err+1.e-10
        print(tau,'error max',np.max(abs(delta)),'lower weighted',np.percentile(low,[0,50,100]))
        print('eigen',np.linalg.eigvalsh(s['Q'][:18,:18])[:6])
        np.savez_compressed('models/'+label+str(k)+'.npz',B=B,err=err,model=model,tau=tau)
def sieve(label,source,rm='.65',rz='1.8',rms='.16865',order='012543',limit='2000000000'):
    p=dict(np.load('models/'+source+'.npz'));model=str(p['model'])
    u=dict(np.load('models/'+model+'.npz'));anchor=str(u['anchor'])
    a=dict(np.load('models/'+anchor+'.npz'))
    rm,rz,rms=map(float,(rm,rz,rms))
    s=minor(u,p['B'],float(p['err']),rm)
    I,low,stats=search6(a,s,list(map(int,order)),rm,rz,rms,maxwork=int(limit),settings=settings2)
    print(stats,flush=True)
    if len(I):
        U=(h[I]-a['x'][25:].reshape(6,3)).reshape(-1,18)
        scores=[]
        for n in range(0,len(U),2000):
            t=U[n:n+2000]
            phi=np.column_stack((np.ones(len(t)),t,features(t)))
            scores.append(((phi@u['Q'].T)**2).sum(1))
        vals=np.concatenate(scores)
        assert np.min(vals-low)>-1.e-9
        take=np.where(vals<=rms*rms+1.e-8)[0]
        j=take[vals[take].argsort()]
        print('accepted',len(j),'min',vals.min(),'loss median',np.median(vals-low))
        for k in j[:3]:print(k,vals[k],desc(I[k]))
        stats.update(accepted=len(j),best=float(vals.min()),minimum_loss=float(min(vals-low)))
        if len(j):
            M=U[j]@u['M'][:23].T
            W=u['W'][:23].reshape(23,-1)
            Y=U[j]
            Z=.5*(Y[:,:,None]*Y[:,None,:]).reshape(len(Y),-1)@W.T
            x=np.tile(a['x'],(len(j),1));x[:,25:]=h[I[j]].reshape(-1,18)
            ref=x.copy();x[:,geoid]+=(M+Z)/metric[geoid]
            np.savez_compressed('models/'+label+'.npz',I=I[j],x=x,ref=ref,M=M,Z=Z,U=Y,c=vals[j],val=vals[j],terms=terms(u,Y))
    stats.update(source=source,anchor=anchor,rm=rm,rz=rz,rms=rms,mode=read('models/'+anchor+'.json')['slot'])
    save('runs/'+label+'.json',stats)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
