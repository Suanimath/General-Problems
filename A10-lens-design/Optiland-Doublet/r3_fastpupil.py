"""GPU Gram matrices for pupil rules in squared radius and field projection."""
import r3_cubature as cb
from r3_physical import *


def source():
    src=Path('r3_shell.cpp').read_text()+'\n'+Path('r3_shell.cu').read_text()
    i=src.index('    for(int field=0;field<3;field++){')
    j=src.index('    double*out=mat+40*id;',i)
    return src[:i]+Path('r3_fastrule.cu').read_text()+src[j:]


def table(n):
    if n in (-3,-5,-7):
        from r3_fieldrule import get
        return np.ascontiguousarray(np.vstack([np.column_stack((a,np.full(len(a),j)))
                                    for j,a in enumerate(get(-n))]))
    if n in (2,3,4):
        a,b=cb.rule(n)
    elif n in (5,6):
        from r3_sept import rule
        a,b=rule(n)
    elif n==0:
        b=grid(5)[0][1:-2].copy()
        a=small(16,1);a[:,1]=0.
    else:
        r,t=n
        a=small(r,1);a[:,1]=0.
        b=small(r,t)
    return np.ascontiguousarray(np.vstack([np.column_stack((u,np.full(len(u),j)))for j,u in enumerate((a,b,b))]))


@lru_cache(None)
def obtain():
    mod=cp.RawModule(code=source(),options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    return mod.get_function('normal_rays'),mod.get_function('take_step'),cp.asarray(angles())


@lru_cache(None)
def points(n):return cp.asarray(table(n))


def flow(z,g,num,n,penalty,lam,step,inspect=False):
    norm,take,ang=obtain()
    nodes=points(n);B=len(z);N=len(nodes)
    assert z.shape==(B,9) and g.shape==(B,2,3)
    assert z.flags.c_contiguous and g.flags.c_contiguous and z.dtype==g.dtype==cp.float64
    gram=cp.empty((B,40));raw=cp.empty(1)
    history=cp.zeros((B,53))
    for j in range(num+1):
        pace(cp)
        norm(((B+1)//2,),(64,),(z,g,nodes,ang,np.int32(B),np.int32(N),gram,np.int32(0),raw))
        if inspect:return gram
        take(((B+63)//64,),(64,),(z,g,gram,history,np.int32(B),np.int32(j==0),np.int32(j==num),
                     np.float64(penalty),np.float64(lam),np.float64(step)))
    return history


def test(tag='r3fastCheck'):
    mat=[];Z=[];P=[]
    for row in read('runs/r3lastangle.json'):
        z,i,s=load(row['key']);assert s==10
        Z.append(z);P.append(i)
    x=cp.asarray(np.stack(Z));g=cp.asarray(G[np.stack(P)])
    for n in (2,3,4,(6,6),(9,9),0):
        raw=flow(x,g,0,n,.75,.45,2.2,True).get()
        assert np.all(raw[:,39]==1.)
        A=np.stack([cb.normal(z,G[i],n)for z,i in zip(Z,P)])
        u,v=np.tril_indices(8)
        s=np.sqrt(np.diagonal(A,axis1=1,axis2=2))
        err=abs(raw[:,:36]-A[:,u,v])/(s[:,u]*s[:,v])
        d=dict(n=n,slots=3*len(table(n)),cases=len(A),relative_max=float(err.max()),
               score_error=float(np.max(abs(raw[:,0]-A[:,0,0]))/400.))
        print(d)
        assert np.max(err)<1.e-9
        mat.append(d)
    out=dict(kernel=sha256(source().encode()).hexdigest(),checks=mat,
             gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':test(*sys.argv[1:])

