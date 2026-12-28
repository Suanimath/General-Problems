"""FP64 physical ray normal matrix on every catalogue pair."""
from r3_shell import *
from r3_bridge_gpu import pairs,base_order,digest
from r2_curvature import transport
from gpu import cp
from duty import pace


def source():return Path('r3_shell.cpp').read_text()+'\n'+Path('r3_shell.cu').read_text()


@lru_cache(None)
def module():
    mod=cp.RawModule(code=source(),options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    return mod.get_function('normal_rays'),mod.get_function('take_step'),cp.asarray(angles())


@lru_cache(None)
def ring(n,t):
    return cp.asarray(small(n,t))


def derivatives(z,g,grid=(3,3),debug=False):
    normal,_,ang=module()
    nodes=ring(*grid)
    B=len(z);N=len(nodes)
    assert z.shape==(B,9)and g.shape==(B,2,3)
    assert z.flags.c_contiguous and g.flags.c_contiguous and z.dtype==g.dtype==np.float64
    gram=cp.empty((B,40))
    raw=cp.empty((B if debug else 1,3,3,N,2,8))
    pace(cp)
    normal(((B+1)//2,),(64,),(z,g,nodes,ang,np.int32(B),np.int32(N),gram,np.int32(debug),raw))
    return gram,raw


def update(z,g,m,h,first,last,w,lam,step):
    _,take,_=module()
    B=len(z)
    assert h.shape==(B,53)and h.flags.c_contiguous and m.shape==(B,40)
    take(((B+63)//64,),(64,),(z,g,m,h,np.int32(B),np.int32(first),np.int32(last),
                np.float64(w),np.float64(lam),np.float64(step)))


def steps(z,g,num,grid=(3,3),penalty=1.,lam=.30,step=2.2,history=False):
    """One evaluation and linear solve per step, plus a final evaluation."""
    h=cp.zeros((len(z),53))
    rows=[]
    for j in range(num+1):
        gram,_=derivatives(z,g,grid)
        update(z,g,gram,h,j==0,j==num,penalty,lam,step)
        if history:rows.append(h.copy())
    return cp.stack(rows)if history else h


def transfer_d(key,P):
    x,index,s=load(key)
    assert s==10 and x[0]>0
    z=np.tile(x,(len(P),1))
    z[:,7]=.5;z[:,8]=.999997
    g=G[P]
    z=transport(z,g[:,:,1],G[index,1])
    return np.ascontiguousarray(z),np.ascontiguousarray(g)


def fixture(device=True):
    keys=[v['key']for v in read('runs/r3lastangle.json')]
    z,I,s=map(np.stack,zip(*(load(k)for k in keys)))
    z[:,7]=.5;z[:,8]=.999997
    for key in ('r3focus','r3split0','r3match6_w0','r3split1'):
        a,i,s=load(key)
        x=np.load('models/r3mb1_seeds.npz')['i'][::23]
        if V[i[0]]>V[i[1]]:x=x[:,::-1]
        y,g=transfer_d(key,x)
        z=np.vstack((z,y));I=np.vstack((I,x))
    if device:return cp.asarray(z),cp.asarray(G[I])
    return z,I


def numerical():
    z,P=fixture(False)
    refs=[19,3,4]
    summaries=[]
    grids=[(3,3),(5,4),(6,7)]
    for grid in grids:
        nodes=small(*grid)
        errors=[]
        native,full=derivatives(cp.asarray(z),cp.asarray(G[P]),grid,True)
        M,A=native.get(),full.get()
        for j in range(len(z)):
            if M[j,39]==0.:
                assert j>=19;continue
            a=values(z[j],G[P[j]],nodes)
            J=canonical(a,nodes)*1.e3
            grad=J.T@J
            q=grad[np.tril_indices(8)]
            e=abs(A[j]-a).max();r=abs(M[j,:36]-q)
            rel=np.linalg.norm(r)/(1.+np.linalg.norm(q))
            element=(r/(1.+abs(q))).max()
            errors.append([e,rel,element])
        w=np.max(errors,axis=0)
        print('gradient',grid,len(errors),w)
        assert np.all(w<[1.e-8,5.e-10,1.e-6])
        summaries.append(dict(grid=grid,tested=len(errors),largest=w.tolist()))
    q=cp.asarray(z);g=cp.asarray(G[P])
    H=steps(q,g,20,(4,4),1.,.3,2.2,True).get()
    assert np.max(np.diff(H[:,:,9],axis=0))<=1.e-11
    assert np.array_equal(q.get(),H[-1,:,:9])
    matches=[]
    for j,v in enumerate(H[-1]):
        if v[9]>1.e15:continue
        a=values(v[:9],G[P[j]],small(4,4))
        rms=canonical(a,small(4,4))[:,0]*1.e3
        diff=abs(rms@rms-v[46])/(1.+v[46])
        assert diff<5.e-8,(j,diff)
        matches.append(diff)
    print('profiled',len(matches),'rel',max(matches))
    result=dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),hash=sha256(source().encode()).hexdigest(),
        gradients=summaries,number=len(matches),relative=max(matches),steps=20,
        profile_trials=len(z),initial_min=float(H[0,:,9].min()),final_min=float(H[-1,:,9].min()))
    Path('runs/r3sweep_check.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def scout(key='r3match6_w0',stride=1021):
    P=pairs(base_order(key));ref=load('r3focus')[1]
    start=np.arange(0,len(P),stride,dtype=int)
    old=load(key)[1];hit=np.flatnonzero((P==ref).all(1))
    idx=np.unique(np.r_[start,hit,np.flatnonzero((P==old).all(1))])
    T=P[idx];z,g=transfer_d(key,T)
    x=cp.asarray(z);g=cp.asarray(g)
    timings=[];t=time.monotonic()
    for r in [(18,(3,3),.75,.45,2.2),(17,(5,4),2.,.03,2.2),(12,(5,4),8.,.004,1.3)]:
        h=steps(x,g,*r).get()
        best=h[:,9].argmin()
        a=np.flatnonzero((T==ref).all(axis=1))
        row=dict(schedule=r,best=int(idx[best]),sc=float(h[best,9]/400.),tested=len(idx),
            physical=int(np.sum(h[:,9]<1.e13)),better_006=int(np.sum(h[:,9]<2.4)),accept=float(h[:,51].mean()),
            test=h[a,9].tolist(),seconds=time.monotonic()-t)
        timings.append(row)
        print('scout',key,row)
    return timings


if __name__=='__main__':
    numerical()
    for k in sys.argv[1:]or ['r3match6_w0','r3split0','r3split1']:scout(k,191)

