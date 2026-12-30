"""A one-dimensional certificate conditional on fixed glass and geometry.

Analytic detector motion moves all colours and fields together. It leaves
the first three fractions of the decomposition unchanged. This permits
an exact Pareto interval, and a consistency check on every measured point.
"""
from d5gc_target import *
def convert(A):return A.tolist()
def excess(x,station):
    a,b,c=station
    return c+x*(a*x+2*b)
def focus_stats(X,V,w):
    mu=X@w;mv=V@w
    D=X-mu[...,None];U=V-mv[...,None]
    a=(U**2)@w;b=(D*U)@w
    acc=lambda v:v.sum((1,2))
    Z=acc((D**2)@w);A=acc(a);B=acc(b);L=(b.sum(2)**2/a.sum(2)).sum(1)
    H=B**2/A
    ax=((L-H).sum(),(Z-L).sum())
    scale=1.e6/3.
    s0=(Z-L).sum()*scale;s1=(L-H).sum()*scale
    G=np.array([A.sum(),B.sum(),H.sum()+ax[1]])*scale
    dp=mu-mu.mean(1,keepdims=True);dv=mv-mv.mean(1,keepdims=True)
    C=np.array([(dv*dv).sum(),(dp*dv).sum(),(dp*dp).sum()+ax[0]])*scale
    return G,C,s0,s1
def optimal(p):
    a,b,c=p
    if a<=0:return (0.,c)
    return (-b/a,c-b*b/a)
def range_gc(S,U):
    # Minimum of C(d) with G(d)<=U, if nonempty.
    G,C=S
    d,value=optimal(G)
    if value>U:return None
    radius=np.sqrt(max(U-value,0.)/G[0])
    x=np.clip(optimal(C)[0],d-radius,d+radius)
    return [float(q) for q in (x,excess(x,C),excess(x,G),d-radius,d+radius)]
def evaluate(key,limit,n=16,m=64):
    X,V,p,w,ws,f=images(key,n,m)
    G,C,gmin,cmin=focus_stats(X,V,w)
    check=[]
    for d in (0.,-.1,.1):
        k=decomposition(X+V*d,V,w)
        check.append(max(abs(k['G']-excess(d,G)),abs(k['C']-excess(d,C))))
    assert max(check)<3.e-9
    d,v=optimal(G+C)
    return dict(key=key,G=convert(G),C=convert(C),invariant_G=gmin,invariant_C=cmin,
       image_shift_mm=d,unrestricted_best=v/1200.,at_same_G=range_gc((G,C),G[2]),
       conditional_C=limit-G[2],error=max(check),shortfall=max(0.,v-limit),
       immutable_miss=max(0.,gmin+cmin-limit))
def test(tag='d5gc_focus'):
    limit=json.loads(Path('models/d5_bestApex.report.json').read_bytes())['score']*1200.
    data=[]
    for key in KEYS:
        r=evaluate(key,limit);v=evaluate(key,limit,32,128)
        err=np.max(abs(np.subtract([r['G'],r['C']],[v['G'],v['C']])))
        assert err<2.e-5
        print(key,r['invariant_G'],r['invariant_C'],r['at_same_G'][1],r['unrestricted_best'],r['immutable_miss'],flush=True)
        data.append(dict(normal=r,dense=v,abs_error=err))
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(limit=limit,rows=data),indent=1)+'\n')
if __name__=='__main__':test(*sys.argv[1:])
