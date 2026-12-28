"""Finite-glass KKT envelopes on alternative active contact manifolds."""
from q4_kkt import *
from itertools import combinations
def setup(model,reg=0.,extra=(),drop=(),gn=False):
    # Shape tangent in scaled coordinates. Add one or both boundaries on
    # neighbouring caps. The active offset is included in the affine map.
    C=model['C']; s=model['slack']; J=model['J']; r=model['spot']
    A=[q for q in model['act']if q not in drop]+list(extra)
    n=len(geoid)
    D=C[A,:n]; T=np.c_[C[A,n:],s[A]]
    W=2*J.T@J
    F=W if gn else model['H']
    regmat=np.diag(np.r_[np.full(n,reg),np.zeros(18)])
    H=F+regmat
    g=2*J.T@r
    V=null_space(D)
    U=np.vstack((V,np.zeros((18,V.shape[1]))))
    P=np.vstack((-np.linalg.pinv(D)@T,np.c_[np.eye(18),np.zeros(18)]))
    rhs=U.T@H@P
    rhs[:,-1]+=U.T@g
    B=U.T@H@U
    mineig=np.linalg.eigvalsh(B)[0]
    if mineig<=0:return None
    M=P-U@np.linalg.solve(B,rhs)
    # Compute the actual multiplier map, including active-set exits.
    v=H@M;v[:,-1]+=g
    lam=np.linalg.pinv(D.T)@v[:n]
    Z=.5*(M.T@H@M)
    Z[-1,:]+=g@M
    Z[-1,-1]+=r@r
    Q=(Z+Z.T)*.5
    G=C@M
    G[:,-1]+=s
    assert abs(G[A]).max()<1.e-7
    return dict(M=M,Q=Q,slack=G,mu=lam,active=np.array(A),minshape=mineig)

def catalog_deltas(a):
    I=a['i'];D=h[catalogue][None,:,:]-a['x'][25:].reshape(6,1,3)
    D[np.linalg.norm(D,axis=2)<1.e-10]=0.
    return D
def pair_data(s,dl,j,k):
    Q=s['Q'];i=slice(j*3,j*3+3);l=slice(k*3,k*3+3)
    x=dl[j];y=dl[k]
    a=(x*(x@Q[i,i]+2*Q[-1,i])).sum(1)+Q[-1,-1]
    b=(y*(y@Q[l,l]+2*Q[-1,l])).sum(1)
    score=(2*x@Q[i,l])@y.T
    score+=a[:,None]
    score+=b[None,:]
    return score

def propose(label='q4two',anchor='q4high',limit='22'):
    limit=int(limit)
    a=dict(np.load('models/'+anchor+'.npz'));d=catalog_deltas(a)
    I=a['i'];x0=a['x']
    old=set()
    for name in ['qt','combine','tricolor','meet','scan','treeA','treeB','shellair','sub2','sub3','block']:
        f=Path('models/'+name+'_ranks.npz')
        if f.exists():old.update(map(tuple,np.load(f)['I']))
    records=[];analysis=[];assign={};modes=[]
    for reg,extra in [(.0004,()),(.0004,(21,)),(.0004,(22,)),(.0004,(21,22)),(.002,(21,)),(.002,(22,)),(.01,(21,22)),(.015,())]:
        s=setup(a,reg,extra)
        if s is None:continue
        m=s['M'];modes.append(dict(reg=reg,extra=extra))
        for j,k in combinations(range(6),2):
            z=pair_data(s,d,j,k)
            z[(d[j]==0).all(1)]=np.inf
            z[:,(d[k]==0).all(1)]=np.inf
            # Consider optical value, trust region and the two contact
            # residuals. Use a separate route for the newly resolved alias.
            alpha=d[j];beta=d[k]
            for face in [21,22]:
                if face in extra:continue
                v=s['slack'][face]
                left=alpha@v[3*j:3*j+3]+v[-1]
                right=beta@v[3*k:3*k+3]
                e=np.minimum(left[:,None]+right[None,:],0.)
                z+=.1*e**2
            left=alpha@m[:23,3*j:3*j+3].T+m[:23,-1]
            right=beta@m[:23,3*k:3*k+3].T
            # Rank in four shape-step scales. Avoid huge material changes
            # around indefinite directions whose costs can go to -infinity.
            dn=(left*left).sum(1)[:,None]+(right*right).sum(1)[None,:]+(left*2)@right.T
            z+=.00004*dn**2
            mix=(np.sum(alpha*alpha,1)[:,None]+np.sum(beta*beta,1)[None,:])
            z+=.00012*mix**2
            top=np.argpartition(z.ravel(),limit*7)[:limit*7]
            cand=top[np.argsort(z.ravel()[top])]
            mkey=len(modes)-1
            # retain a row and a column that specifically involve silica
            u=np.flatnonzero(catalogue==len(names)-1)[0]
            special=[u*len(z)+z[u].argmin(),z[:,u].argmin()*len(z)+u]
            count=0
            for id0 in [*special,*cand]:
                l,r=divmod(int(id0),len(z));pair=(int(catalogue[l]),int(catalogue[r]))
                arr=I.copy();arr[j],arr[k]=pair
                key=tuple(arr)
                if key in old or key in assign:continue
                dh=np.r_[(h[arr]-h[I]).reshape(-1),1.]
                u0=s['M']@dh
                F=s['slack']@dh
                lamb=s['mu']@dh
                score=float(z[l,r])
                x=x0.copy();x[free]+=u0/metric[free];x[25:]=h[arr].reshape(-1)
                old_step=np.linalg.norm(u0[:23])
                deltaQ=dh@s['Q']@dh
                assign[key]=len(records)
                records.append((arr,x,score,old_step,deltaQ,F.min(),lamb.min(),mkey,j,k))
                count+=1
                if count>=limit:break
            analysis.append((mkey,j,k,float(z.min()),float(dn.ravel()[cand[0]]),count))
        print(reg,extra,'n',len(records),'best',min(y[2] for y in records))
    keys=['I','x','c','norm','pred','slack','mu','chart','first','second']
    data={k:np.stack(v) for k,v in zip(keys,zip(*records))}
    np.savez_compressed('models/'+label+'.npz',**data)
    save('runs/'+label+'.json',dict(anchor=anchor,source=sha('models/'+anchor+'.npz'),n=len(records),modes=modes,stats=analysis,old=len(old)))
    for j in np.argsort(data['c'])[:10]:
        print('proposal',j,desc(data['I'][j]),np.round([data[k][j] for k in keys[2:7]],7))
if __name__=='__main__':propose(*sys.argv[1:])
