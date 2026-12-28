"""Price discrete pairs *conditionally* on all other catalogue polytopes.

For each nonnegative dual solution, eliminating all unconstrained
variables gives the same quadratic in the two spectra plus an affine
cut. Evaluate the entire Cartesian product with separable BLAS updates.
Only the local quadratic relaxation can be screened by these bounds.
"""
from p4_lock import *
from itertools import combinations

def pricing(sl,i,j,K=12,verify=False,limit=320):
    sl.define([i,j])
    a=np.asarray(sl.S[i]);b=np.asarray(sl.S[j])
    n,m=len(a),len(b)
    x=np.column_stack((np.ones(n),V[a]-sl.offset[:3]))
    y=V[b]-sl.offset[3:]
    R=sl.R
    # separate quadratic and the linear term from each dual cut
    A=np.einsum('ij,ij->i',x@R[:4,:4],x)
    B=np.einsum('ij,ij->i',y@R[4:,4:],y)
    D=2*(x@R[:4,4:])@y.T
    D+=A[:,None];D+=B[None,:]
    forbidden=sl.mask&(1<<i)and j==i+1
    if forbidden:D[a[:,None]==b]=np.inf
    if sl.mask:
        for k in range(6):
            if len(sl.S[k])!=1:continue
            if abs(i-k)==1 and sl.mask&(1<<min(i,k)):D[a==sl.S[k][0],:]=np.inf
            if abs(j-k)==1 and sl.mask&(1<<min(j,k)):D[:,b==sl.S[k][0]]=np.inf
    def bound(p,q):
        return D+((x@q[:4]+p)[:,None]+(y@q[4:])[None,:])
    lower=np.maximum(D,bound(*sl.cut(sl.mu)))
    r=min(3*K+12,len(a)*len(b)-1)
    ids=np.argsort(lower.ravel()) if len(a)*len(b)<=500 else np.argpartition(lower.ravel(),r)[:r]
    ids=ids[np.argsort(lower.ravel()[ids])]
    top=[]
    cuts=[];done=set()
    def eval_pair(l,best):
        row,col=divmod(int(l),m)
        t=np.r_[x[row],y[col]]
        u,d,base,q,z,ck,f=sl.optimize(t)
        if verify:assert d<u+5.e-8 and best<u+5.e-8,(d,u,best,ck)

        top.append((u,(a[row],b[col]),z,d,l,ck,f,best))
        cuts.append((base,q))
        done.add(int(l))
        return base,q
    # A small pilot set produces a valid upper cost for the shortlist
    # up to the reported inner primal tolerances.
    for index in ids[:K+2]:
        current=lower.ravel()[index]
        if not np.isfinite(current):break
        eval_pair(index,current)
    for base,q in cuts[::max(1,len(cuts)//3)][:4]:
        np.maximum(lower,bound(base,q),out=lower)
    lower.ravel()[list(done)]=np.inf
    top.sort(key=lambda a:a[0])
    maxcost=top[K-1][0] if len(top)>=K else np.inf
    active=np.flatnonzero(lower.ravel()<=maxcost+2.e-8)
    retained=len(active)
    if retained>900000:
        # Limit memory without discarding any lower cost from the screen.
        def update(p,q):np.maximum(lower,bound(p,q),out=lower)
        for k in range(max(0,limit-len(top))):
            index=lower.argmin();cur=lower.ravel()[index]
            if cur>maxcost+2.e-8:break
            if not np.isfinite(cur):break
            base,q=eval_pair(index,cur)
            update(base,q);lower.ravel()[index]=np.inf
            top.sort(key=lambda a:a[0]);maxcost=top[K-1][0]
        nextbest=lower.min()
    elif retained:
        row,col=np.divmod(active,m)
        T=np.column_stack((x[row],y[col]))
        lo=lower.ravel()[active];raw=D.ravel()[active]
        for base,q in cuts:np.maximum(lo,raw+base+T@q,out=lo)
        for k in range(max(0,limit-len(top))):
            cur=int(lo.argmin())
            if lo[cur]>maxcost+2.e-8:break
            base,q=eval_pair(active[cur],lo[cur]);lo[cur]=np.inf
            np.maximum(lo,raw+base+T@q,out=lo)
            top.sort(key=lambda a:a[0])
            maxcost=top[K-1][0]
        nextbest=min(maxcost+2.e-8,lo.min())
    else:nextbest=lower.min()
    info=(len(a)*len(b),len(top),retained,float(nextbest),float(maxcost),bool(nextbest>=maxcost))
    return top[:K],info


def test(root='f4c'):
    x,I=load_root(root)
    rng=np.random.default_rng(5129)
    for i,j in [(0,5),(2,3),(3,4)]:
        S=list(product)
        for k in [i,j]:
            near=np.argsort(np.linalg.norm(V[catalogue]-raw(x)[25+3*k:28+3*k],axis=1))[:75]
            S[k]=tuple(np.unique(np.r_[I[k],catalogue[rng.choice(near,15,replace=False)]]))
        sl=RawSlice(x,tuple(S))
        vals,info=pricing(sl,i,j,8,True)
        p=np.array([(u,v)for u in S[i]for v in S[j]])
        truth=sorted(sl.optimize(np.r_[1.,V[k].ravel()-sl.offset])[0] for k in p)
        err=max(abs(np.array([a[0]for a in vals])-np.array(truth[:8])))
        print('test',i,j,info,err)
        assert err<1.e-8
def scan(key,tag,held='0',count='10',preset='f4c',level='7',lam='.000026'):
    x,I=load_root(key)
    S=scopes(I,[int(v)-1 for v in held])
    sl=RawSlice(x,S,int(level),lam=float(lam),preset=preset)
    start=time.monotonic();data={}
    for i,j in combinations([t for t in range(6)if len(S[t])>1],2):
        best,info=pricing(sl,i,j,int(count))
        out=dict(pair=[i+1,j+1],info=list(info[:3])+[v if np.isfinite(v)else None for v in info[3:]],
           rms=[math.sqrt(t[0])for t in best],ids=[desc(t[1])for t in best],
           delta=[float(t[0]-t[3])for t in best])
        data[str(i+1)+str(j+1)]=out
        print('pair',i+1,j+1,round(out['rms'][0],7),out['ids'][0],info[:3],info[5],round(time.monotonic()-start,2),flush=True)
        save('runs/'+tag+'.json',data)
if __name__=='__main__'and sys.argv[1]=='test':test(*sys.argv[2:])
if __name__=='__main__'and sys.argv[1]=='scan':scan(*sys.argv[2:])


def lift(x,S,pair,mats,steps=4,level=7,preset='f4c',w0=.000028):
    """Straight path only in selected index coordinates. All other lenses remain refittable."""
    T=list(S);free=[]
    for j,mat in zip(pair,mats):
        T[j]=(int(mat),)
        free.extend(range(25+3*j,28+3*j))
    T=tuple(T);y=x.copy()
    old=raw(x)[free];d=V[list(mats)].ravel()-old
    hist=[]
    for k in range(1,steps+1):
        sl=RawSlice(y,S,level,12.,w0,preset)
        sl.define(pair)
        t=old+(k/steps)*d
        v=sl.optimize(np.r_[1.,t-sl.offset])
        final=k==steps
        J=T if final else S
        phases=([(7,8.,30),(13,45.,24)] if final else [(level,10.,20)])
        for blend in [1.,.4,0.]:
            z=raw(y)*(1-blend)+raw(v[4])*blend;z[free]=t
            out=refine(optical(z),J,phases,.00015,preset,omit=free)
            if out is not None:break
        if out is None:return None
        y,c,logs=out
        if c>.8:return None
        assert max(abs(raw(y)[free]-t))<1.e-8
        hist.append([k/steps,math.sqrt(v[0]),float(c),logs[-1][5],logs[-1][6],sum(logs[-1][-2:])])
    if all(len(t)==1 for t in T) and c<.215:
        out=refine(y,T,[(14,650.,20),(16,3300.,14)],.00001,preset)
        if out is None:return
        y,c,logs=out
        assert max(abs(qc.inverse(y[25:].reshape(6,3))-G[[v[0]for v in T]]).ravel())<1.e-10
    return y,c,T,hist

def walk(root,tag,order='452613',width='10',picks='8',counts='4',preset='f4c',reg='.000026'):
    x,I=load_root(root)
    order=np.array([int(q)-1 for q in order]).reshape(-1,2)
    locked=tuple(int(j)for j in range(6)if j not in order)
    S=scopes(I,locked)
    top=[(0.,x,S,(),())];t0=time.monotonic();stats=[];seen=set()

    for k,pair in enumerate(order):
        outcomes=[]
        first=0
        for _,x,S,path,history in top:
            sl=RawSlice(x,S,7,18.,float(reg),preset)
            keep=max(int(width),int(picks))if not k else int(picks)
            vals,report=pricing(sl,*pair,keep)
            for val,idx,p,*others in vals:
                sign=path+idx
                if sign in seen:continue
                seen.add(sign)
                steps=int(counts)
                if max(np.linalg.norm(qc.h[list(idx)]-x[25:].reshape(6,3)[pair],axis=1))<.055:steps=1
                ret=lift(x,S,pair,idx,steps,7,preset,float(reg))
                first+=1
                if not ret:continue
                y,c,T,logs=ret
                if c<.32:outcomes.append((c,y,T,sign,history+((val**.5,c),)))
        if not outcomes:
            print('empty',tag,k,first,flush=True);break
        outcomes.sort(key=lambda a:a[0])
        best=outcomes[0]
        stats.append([k,first,len(outcomes),best[0],time.monotonic()-t0])
        print('step',tag,*stats[-1],desc(best[3]),best[-1],flush=True)
        ids=[[t[0]if len(t)==1 else -1 for t in q[2]]for q in outcomes]
        np.savez('models/'+tag+'.npz',x=[q[1]for q in outcomes],I=ids,c=[q[0]for q in outcomes],
              history=[q[4]for q in outcomes],statistics=stats,root=root,order=order,complete=k==len(order)-1,preset=preset)
        top=outcomes[:int(width)]
if __name__=='__main__'and sys.argv[1]=='walk':walk(*sys.argv[2:])

