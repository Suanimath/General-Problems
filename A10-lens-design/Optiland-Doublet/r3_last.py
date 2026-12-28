"""Close the remaining all-focal-length cases via sixth order Taylor models."""
from r3_focal import *
import ctypes as ct
import tempfile,subprocess


def derivative(A):
    return [a*float(j) for j,a in enumerate(A)if j]


def prod(A,B):
    z=[box(0.) for _ in range(len(A)+len(B)-1)]
    for j,a in enumerate(A):
        for k,b in enumerate(B):z[j+k]=z[j+k]+a*b
    return z


def sub(A,B):
    assert len(A)==len(B)
    return [a-b for a,b in zip(A,B)]


def value(A,t):
    v=A[-1]
    for a in A[-2::-1]:v=v*t+a
    return v


def fuel(x,so):
    lib=ct.CDLL(str(so))
    fun=lib.lastmoments
    fun.argtypes=[ct.c_void_p]*4+[ct.c_int,ct.c_void_p,ct.c_void_p]
    fun.restype=ct.c_int
    nodes,_,angles=pupil()
    def get(glass,r):
        args=[x,glass,angles,nodes]
        assert all(t.flags.c_contiguous and t.dtype==np.float64 for t in args)
        domain=np.array(r.pair())
        out=np.empty((3,7,2))
        n=fun(*[t.ctypes.data for t in args],len(nodes),domain.ctypes.data,out.ctypes.data)
        assert n==out.size
        return Interval(out[:,:,0],out[:,:,1])
    def calc(pair,lo,hi,points=1024):
        glass=G[pair]
        mid=box(float((lo+hi)*.5))
        center=get(glass,mid)
        broad=get(glass,Interval(lo,hi))
        A,B,C=[[center[j,l]for l in range(6)]+[broad[j,6]]for j in range(3)]
        # Build the centered variance times slope energy BEFORE evaluation.
        # This cancels the common defocus and the strong change of focus with q.
        N=sub(prod(A,C),prod(B,B))
        dN=sub([a+b for a,b in zip(prod(derivative(A),C),prod(A,derivative(C)))],
               [2.*b for b in prod(B,derivative(B))])
        P=sub(prod(dN,C),prod(N,derivative(C)))
        edges=np.linspace(lo,hi,points+1)
        assert edges[0]==lo and edges[-1]==hi
        u=Interval(edges[:-1],edges[1:])
        t=u-mid
        c=value(C,t)
        assert c.l.min()>0.
        m=2500.*value(N,t)/(9.*c)
        dmdq=2500.*value(P,t)/(9.*c.square())
        fac=-(1.+u).square()/100.
        dmdf=dmdq*fac
        index=int(np.argmin(m.l))
        end=box(lo)-mid
        at_limit=2500.*value(N,end)/(9.*value(C,end))
        low=float(m.l[index])
        if dmdf.h.max()<0:low=max(low,float(at_limit.l))
        return dict(labels=[names[k]for k in pair],lower=low,at_left=at_limit.pair(),
                    analytic=dmdf.h.max().item()<0,focus_slope=[float(dmdf.l.min()),float(dmdf.h.max())],
                    interval=[float(lo),float(hi)],least_bound_q_slice=u[index].pair(),
                    jet=np.stack((center.l,center.h),axis=-1).tolist(),
                    remainder=np.stack((broad.l[:,6],broad.h[:,6]),axis=-1).tolist())
    return calc


def run(tag):
    doc=read('runs/'+tag+'.json')
    start=time.monotonic()
    with np.load('runs/'+tag+'.npz')as d:
        P=d['i'][d['retained']]
    anchor=G[load(doc['reference'])[1]]
    assert len(P)==doc['retained']
    x=np.array(doc['shape'])
    results=[]
    with tempfile.TemporaryDirectory()as td:
        so=Path(td)/'scale.so'
        subprocess.run(['g++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off','-fPIC',
                        '-shared','r3_scale.cpp','-o',str(so)],check=True)
        test=fuel(x,so)
        for pair in P:
            row=test(pair,q.l,q.h)
            row['reference']=bool(np.array_equal(G[pair],anchor))
            row['low_for_all_f']=row['lower']
            print(row['labels'],row['lower'],'slope',row['focus_slope'],'elapsed',round(time.monotonic()-start,1))
            results.append(row)
    alternatives=[a for a in results if not a['reference']]
    others=sum(a['lower']<=doc['threshold']for a in alternatives)
    print('others',others,'smallest alternative bound',min((a['lower']for a in alternatives),default=None))
    Path('runs/'+tag+'_last.json').write_text(json.dumps(dict(remaining_alternatives=others,
             threshold=doc['threshold'],results=results),indent=2)+'\n')


if __name__=='__main__':run(sys.argv[1])

