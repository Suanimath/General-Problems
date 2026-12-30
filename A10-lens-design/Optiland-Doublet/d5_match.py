"""Discrete materials plus independent continuous shape samples on the two
arms of a common first-order frame. Search the exact leading eight-mode
metric using sorted Abbe order and disjoint rectangles. Re-evaluate on real rays.
"""
from d5_weld import *
from d5_stationary import ranks
from d4_front import V
from scipy.spatial import cKDTree
from collections import Counter
def nearest(L,R,lc,rc,sign):
    # Top one left match for each right row. For sign=+1, require Vl<Vr.
    # Split recursively until small rectangular lists can be solved by
    # direct distances. Every eligible pair belongs to exactly one rectangle.
    Q=sign*V[lc];W=sign*V[rc]
    vals=np.unique(np.r_[Q,W])
    A=np.argsort(Q);B=np.argsort(W)
    Q=Q[A];W=W[B]
    score=np.full(len(R),np.inf);index=np.full(len(R),-1,int)
    total=0;visited=0
    def part(a,b,c,d,j,k):
        nonlocal total,visited
        if a>=b or c>=d or j+1>=k:return
        if k-j<=8:
            # Small enough not to allocate a product for a whole catalogue.
            Y=B[c:d]
            D=A[a:b]
            Z=R[Y,None,:]+L[None,D,:]
            q=np.einsum('ijk,ijk->ij',Z,Z)
            mask=Q[a:b][None,:]<W[c:d][:,None]
            q[~mask]=np.inf
            i=q.argmin(1);r=q[np.arange(len(Y)),i]
            good=r<score[Y]
            score[Y[good]]=r[good];index[Y[good]]=D[i[good]]
            total+=int(mask.sum());visited+=1
            return
        l=(j+k)//2
        x=int(Q.searchsorted(vals[l]));y=int(W.searchsorted(vals[l]))
        if x>a and d>y:
            Y=B[y:d];D=A[a:x]
            # All pairs in this rectangle have the right Abbe order.
            q=cKDTree(L[D]).query(-R[Y],k=1,eps=0.,workers=1)
            r=q[0]**2;good=r<score[Y]
            score[Y[good]]=r[good];index[Y[good]]=D[q[1][good]]
            total+=(x-a)*(d-y);visited+=1
        part(a,x,c,y,j,l);part(x,b,y,d,l,k)
    part(0,len(Q),0,len(W),0,len(vals))
    assert total==int(Q.searchsorted(W).sum())
    return score,index,total,visited
def bases(rng,num=10):
    pool=['d5_bestApex','d5_bestLift','d4contractI','d4exp2','d4sagRel','d5_bestA']
    for f in pool[:num]:
        x,i,s=load(f);yield f,x,i
    if num<=len(pool):return
    # Preserve diversity of first-order frames without looking at the new scores.
    data=[]
    for src in ('d5_sphAFit','d5_apexAFit','d4RevGo','d4TXF'):
        q=np.load('models/'+src+'.npz')
        for j,xx in enumerate(q['z']):
            if 'cost'in q and q['cost'][j]>.048:continue
            data.append((src+'/'+str(j),xx,q['I'][j]))
    x=np.array([t[1]for t in data]);i=np.array([t[2]for t in data])
    M,h,k=frame(x,i)
    sel=(M[:,0]>.25)&(M[:,0]<2.)&(abs(M[:,3])>.15)&(abs(M[:,5])<.07)
    y=np.column_stack([M[:,0],M[:,1]/100.,80*M[:,2],M[:,3],50*M[:,5],k/50.])
    y=y/np.array([.3,.8,.6,.8,.6,.5])
    r=np.ones(len(y))*np.inf;ids=np.flatnonzero(sel)
    for j in range(num-len(pool)):
        z=int(rng.choice(ids))if j==0 else int(np.argmax(np.where(sel,r,-np.inf)))
        yield data[z]
        r=np.minimum(r,np.linalg.norm(y-y[z],axis=1));sel[z]=False
def arms(x,i,nh,nk,rng,span=1.,catalog=None):
    if catalog is None:catalog=np.asarray(unique)
    M,h,k=frame(x,i);B,b,u,v,f,z=M[0];h=float(h[0]);k=float(k[0])
    if min(abs(v),abs(B))<.02:raise ValueError('frame singular')
    # At fixed second-column transfer h=b-v*g. Delta in mm.
    c=x[4]*10.
    g=c+rng.uniform(-1.,1.,(len(catalog),nh))*span*np.maximum(2.,.65*c)
    g[:,0]=c
    if nh>2:g[:,1]=rng.uniform(.02,.95,len(catalog))*max(.3,c)
    if nh>3:g[:,2]=np.exp(rng.uniform(-2.,3.1,len(catalog)))
    g=np.clip(g,1.e-5,150.)
    H=b-g.ravel()*v
    lc=np.repeat(catalog,nh)
    ok=(H*G[lc,1]>=2.00005)&(abs(B-u*g.ravel())>.10)
    H=H[ok];lc=lc[ok]
    # Rear ray power and reduced thickness may both vary independently.
    # Stratified range includes the unmodified geometry.
    ri=np.repeat(catalog,nk)
    W=np.broadcast_to(M,(len(ri),6)).reshape(-1,nk,6).copy()
    K=k*np.exp(rng.uniform(-1.,1.,(len(catalog),nk))*span*.37)
    perm=np.arange(nk,dtype=float)
    width=max(.0008,.10*abs(z))*span
    W[:,:,5]+=rng.normal(size=K.shape)*width
    K[:,0]=k;W[:,0,5]=z
    if nk>2:
        K[:,1]=k*np.exp(rng.uniform(-.05,.05,len(catalog)))
        W[:,1,5]=z*k/K[:,1]
    if nk>3:
        K[:,2]=np.clip(k*np.exp(rng.uniform(-1.,1.,len(catalog))),1.6,180.)
        W[:,2,5]=rng.uniform(-.3,.3,len(catalog))/K[:,2]
    W=W.reshape(-1,6);K=K.ravel()
    ok=(G[ri,1]*K>=2.00005)&(B+W[:,5]*K>.54)&(B+W[:,5]*K<2.4)&(abs(W[:,5])<.12)
    K=K[ok];ri=ri[ok];W=W[ok]
    I1=np.column_stack([lc,np.full(len(lc),i[1])]);I2=np.column_stack([np.full(len(ri),i[0]),ri])
    left=beams(M[0],H,k,I1)
    right=beams(W,h,K,I2)-beams(M[0],h,k,i[None,:])
    return left,right,lc,ri,H,W,K
def run(tag='d5_match',num='8',nh='4',nk='7',max_per='24',seed='41037'):
    assert not Path('models/'+tag+'.npz').exists()
    rng=np.random.default_rng(int(seed));tic=time.monotonic()
    rows=[];works=[];charts=[]
    for j,(key,x,i) in enumerate(bases(rng,int(num))):
        M,h,k=frame(x,i)
        s=10 if x[0]>=0. else 0
        try:physical,b0,sl=projection(x,i,s)
        except ArithmeticError:continue
        model=coordinates(x,i)[0];drift=physical-model
        chart=dict(frame=j,origin=key,anchor=x.tolist(),pair=[int(v)for v in i],slot=s,
            e0=model.tolist(),e1=physical.tolist(),anchor_cost=b0,anchor_slack=sl)
        charts.append(chart)
        try:Left,Right,lc,rc,H,W,K=arms(x,i,int(nh),int(nk),rng,span=1.+.5*(j%3))
        except ValueError:continue
        sign=np.sign(M[0,2])
        for ell,weight in enumerate((0.,1.,.5,1.3)):
            bias=drift*weight
            score,idx,total,visited=nearest(Left,Right+bias,lc,rc,sign)
            Y=np.flatnonzero(idx>=0)
            ids=np.column_stack([lc[idx[Y]],rc[Y]])
            # The real score and inequalities are checked later.
            ix=ranks(ids,score[Y])[:int(max_per)]
            a=idx[Y[ix]];b=Y[ix];pair=ids[ix]
            if not len(a):continue
            q=join(W[b],H[a],K[b],pair)
            vec=coordinates(q,pair)+bias
            miss=np.max(abs(vec-(Left[a]+Right[b]+bias)))
            assert miss<1.e-6
            true=[]
            for t,(z,I)in enumerate(zip(q,pair)):
                try:
                    r,g,u=ref.trace(z,I,s,4,7)
                    val=r@r
                    delta=g.min()
                except ArithmeticError:val=1.e20;delta=-1.e20
                true.append([val,delta])
                rows.append((z,I,s,j*4+ell,score[b[t]],val,delta))
            r=np.array(true)
            log=dict(frame=j,fraction=weight,front=len(Left),rear=len(Right),eligible_combinations=total,
                     rectangles=visited,tested=len(ix),model_min=float(score[b[0]]),initial_min=float(r[:,0].min()),
                     valid=int(sum(r[:,1]>=-1.e-8)),separation_error=float(miss))
            works.append(log)
        print(j,key,'stored',len(rows),'best unrefined',min(r[5]for r in rows),'elapsed',time.monotonic()-tic,flush=True)
    z,I,S,groups,proxy,score,slack=map(np.array,zip(*rows))
    out=dict(keys=charts,seed=int(seed),nh=int(nh),nk=int(nk),num=int(num),trials=works,max_per=int(max_per),
             elapsed=time.monotonic()-tic,observations=len(z),pairs=len(np.unique(I,axis=0)))
    np.savez_compressed('models/'+tag+'.npz',z=z,I=I,s=S,group=groups,R=np.column_stack([score,proxy,slack]))
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])

