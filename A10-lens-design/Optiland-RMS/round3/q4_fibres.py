"""Condition the response on two exact glass choices, then jointly decode two more.
The inner pair is allowed its full second-order response, including its cross
derivatives with the outer pair. The latter's own quadratic term is restored
on reranking. This is a search heuristic, not a lower bound on the optics.
"""
from q4_beam import *
ind3=np.triu_indices(3)
ind6=np.triu_indices(6)
def extended(u,alpha,beta):
    P=np.zeros((18,190));P[:,1:19]=np.eye(18)
    K=u['W'][:23,tri[0],tri[1]].copy()
    K[:,tri[0]==tri[1]]*=.5
    A=np.column_stack([np.zeros(23),u['M'][:23],K])
    return np.vstack((u['Q'],np.sqrt(alpha)*P,np.sqrt(beta)*A))
def parts(Q,inner,outer,z):
    i=split3(inner);o=split3(outer)
    D=Q[:,1:19];K=np.zeros((len(Q),18,18))
    K[:,tri[0],tri[1]]=Q[:,19:]
    K[:,tri[1],tri[0]]=Q[:,19:]
    K[:,np.arange(18),np.arange(18)]*=2
    # z fixes the other two materials.
    assert max(abs(z[np.r_[i,o]]))<1e-9
    DZ=D+K@z
    Y=Q[:,0]+D@z+.5*(K@z)@z
    K0=K[:,i[ind6[0]],i[ind6[1]]].copy()
    K0[:,ind6[0]==ind6[1]]*=.5
    A=np.column_stack((Y,DZ[:,i],K0))
    B=np.concatenate((DZ[:,o,None],K[:,o][:,:,i]),axis=2).reshape(len(Q),42)
    return A.T@A,B.T@A,B.T@B
def conditioned(abc,X):
    aa,ba,bb=abc
    m=len(X)
    y=np.column_stack((np.ones(m),X))
    v=np.column_stack((y,X[:,ind6[0]]*X[:,ind6[1]]))
    u=(y[:,:,None]*y[:,None,:]).reshape(m,-1)
    val=((v@aa)*v).sum(1)
    g=((v@ba.T).reshape(m,6,7)@y[:,:,None]).reshape(m,6)
    H=(u@bb.reshape(6,7,6,7).transpose(1,3,0,2).reshape(49,36)).reshape(m,6,6)
    w=-np.linalg.solve(H,g[:,:,None])[:,:,0]
    l=val+(w*g).sum(1)
    return l,w,H
def preselect(abc,D,inner,cap):
    u,v=inner
    left=np.repeat(np.arange(len(D[u])),len(D[v]))
    right=np.tile(np.arange(len(D[v])),len(D[u]))
    X=np.c_[D[u][left],D[v][right]]
    shape=[]
    for i in range(0,len(left),10000):
        val,w,H=conditioned(abc,X[i:i+10000])
        shape.append(val)
    key=np.concatenate(shape)
    select=key.argsort()[:cap]
    print('inside',u,v,len(key),'predicted min',key[select[0]],'selected ceiling',key[select[-1]],flush=True)
    return left[select],right[select],X[select]
def nearest(H,z,E,k=1):
    # (b-z)^T H (b-z) for every candidate b. Return k short-listed row indices.
    L=-2*(H@z[:,:,None])[:,:,0]
    val=-.5*(L*z).sum(1)
    quad=H[:,ind3[0],ind3[1]].copy()
    quad[:,ind3[0]!=ind3[1]]*=2
    A=np.c_[val,L,quad]
    V=np.c_[np.ones(len(E)),E,E[:,ind3[0]]*E[:,ind3[1]]]
    P=A@V.T
    if k==1:return P.argmin(1)[:,None]
    return np.argpartition(P,k-1,axis=1)[:,:k]
def proposals(abc,inner,outer,X,left,right,I0,D,cand,k):
    out=[]
    for reverse in [0,1]:
        a,b=outer[::(-1 if reverse else 1)]
        for n in range(0,len(X),512):
            s=slice(n,n+512)
            val,w,H=conditioned(abc,X[s])
            if reverse:
                perm=[3,4,5,0,1,2];w=w[:,perm];H=H[:,perm][:,:,perm]
            B=H[:,3:,3:]
            W=np.linalg.solve(B,H[:,3:,:3])
            A=H[:,:3,:3]-H[:,:3,3:]@W
            chosen=nearest(A,w[:,:3],D[a],k)
            delta=D[a][chosen]-w[:,None,:3]
            tgt=w[:,None,3:]-delta@W.transpose(0,2,1)
            matched=nearest(np.repeat(B,k,axis=0),tgt.reshape(-1,3),D[b],1)[:,0]
            I=np.tile(I0,(len(matched),1))
            I[:,inner[0]]=np.repeat(cand[inner[0]][left[s]],k)
            I[:,inner[1]]=np.repeat(cand[inner[1]][right[s]],k)
            I[:,a]=cand[a][chosen.ravel()]
            I[:,b]=cand[b][matched]
            out.append(I)
    return np.vstack(out)
def score(u,a,ids,alpha,beta):
    delta=(h[ids]-a['x'][25:].reshape(6,3)).reshape(len(ids),18)
    A=extended(u,alpha,beta)
    out=[]
    for n in range(0,len(ids),4096):
        d=delta[n:n+4096]
        X=np.c_[np.ones(len(d)),d,features(d)]
        y=X@A.T
        out.append((y*y).sum(1))
    return np.concatenate(out)
def run(label,model,r='1.08',groups='3425',cap='12000',k='5',limit='480',alpha='.0003',beta='.00018'):
    tic=time.perf_counter()
    cap,k,limit=map(int,(cap,k,limit))
    alpha,beta=map(float,(alpha,beta))
    u=dict(np.load('models/'+model+'.npz'));anchor=str(u['anchor'])
    d=read('models/'+anchor+'.json');a=dict(np.load('models/'+anchor+'.npz'))
    h0,cand,D,V=setup_domain(u,a,float(r))
    print('anchor',anchor,d['slot'],[len(v)for v in cand])
    I0=np.array([v[0]for v in cand])
    outputs=[]
    for group in groups.split(','):
        x=list(map(int,group))
        assert len(set(x))==4
        inner=x[:2];outer=x[2:]
        z=h[I0]-h0;z[x]=0.
        abc=parts(extended(u,alpha,beta),inner,outer,z.ravel())
        left,right,E=preselect(abc,D,inner,cap)
        ids=proposals(abc,inner,outer,E,left,right,I0,D,cand,k)
        outputs.append(ids)
    I=np.unique(np.vstack(outputs),axis=0)
    cost=score(u,a,I,alpha,beta)
    print('predictions',len(I),'min',cost.min(),'best',desc(I[cost.argmin()]),flush=True)
    seen=known()
    take=[i for i in cost.argsort()if tuple(I[i])not in seen][:limit]
    if not take:return
    A0=I[take];U=(h[A0]-h0).reshape(-1,18)
    vals=terms(u,U)
    M=U@u['M'][:23].T
    W=u['W'][:23].reshape(23,-1)
    B=(U[:,:,None]*U[:,None,:]).reshape(len(U),-1)
    Z=.5*B@W.T
    shape=M+Z
    x=np.tile(a['x'],(len(A0),1));x[:,25:]=h[A0].reshape(-1,18)
    ref=x.copy()
    x[:,geoid]+=shape/metric[geoid]
    sur=vals[:,[0,1,2,4,5]].sum(1)
    best=sur.argmin()
    print('new',len(A0),'best',sur[best],'profile',np.linalg.norm(shape[best]),desc(A0[best]),'elapsed',time.perf_counter()-tic)
    save('runs/'+label+'.json',dict(anchor=anchor,model=model,r=float(r),alpha=alpha,beta=beta,k=k,cap=cap,groups=groups,
        projected=sum(len(y)for y in outputs),unique=len(I),chosen=len(A0),elapsed=time.perf_counter()-tic,
        minimum=float(sur[best]),mode=d['slot']))
    np.savez_compressed('models/'+label+'.npz',I=A0,U=U,ref=ref,x=x,terms=vals,c=sur,val=cost[take],M=M,Z=Z)
if __name__=='__main__':run(*sys.argv[1:])
