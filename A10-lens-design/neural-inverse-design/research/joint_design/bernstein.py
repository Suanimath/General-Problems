"""J13. Best-first subdivision of the product of two rational curves.

Bounds are mathematical bounds in exact arithmetic. This implementation
uses binary64 and reports numerical enclosure gaps, not rigorous intervals.
"""
from laurent import *

def knots(n=8):
    t=.5-.5*np.cos(np.pi*np.arange(n+1)/n)
    M=np.column_stack([comb(n,i)*(1.-t)**(n-i)*t**i for i in range(n+1)])
    L=np.array([[comb(i,j)*.5**i for j in range(n+1)] for i in range(n+1)])
    return t,np.linalg.inv(M),L,L[::-1,::-1].copy(),L[-1]
S,INV,L,R,MID=knots()
def control(s,b,W,r):
    """Homogeneous Bernstein control points on one positive-pole-free arc."""
    x,y=s.interval(b)
    t=x+(y-x)*S
    v=ch.chebvander(t,8)@s.coef
    d=(1.+t*s.k)**4
    # D has degree four. The following is its exact degree elevation, up to fp.
    a=(1+s.k*x);h=(1+s.k*y)
    q=np.array([comb(4,j) for j in range(5)])
    D=np.convolve(q*a**np.arange(4,-1,-1)*h**np.arange(5),q)/np.array([comb(8,j) for j in range(9)])
    require(np.min(D)>0.,'positive denominator')
    X=np.column_stack([INV@(v@W.T)+D[:,None]*r,D])
    require(np.max(abs(D-INV@d))<1.e-10,'denominator')
    return X

def positions(X):return X[:,:-1]/X[:, -1:]
def middle(X):
    c=MID@X
    return c[:-1]/c[-1]
def estimate(X,Y,bestvec):
    """Every sum belongs to convex hull(X) + convex hull(Y).
    Project onto directions suggested by the local model and current best.
    No need to form all 81 sums, square a 2D polynomial, or assume convexity."""
    x=positions(X);y=positions(Y)
    a=middle(X);b=middle(Y)
    u=a+b
    # Chord is another way to propose a separating normal.
    t=x[-1]-x[0];s=y[-1]-y[0]
    c=x[0]+y[0]
    aa=t@t;bb=s@s;ab=t@s;ct=-t@c;cs=-s@c
    det=aa*bb-ab*ab
    if det>1.e-15*aa*bb:
        j=np.clip((ct*bb-cs*ab)/det,0.,1.)
        k=np.clip((cs*aa-ct*ab)/det,0.,1.)
    else:j=k=.5
    h=c+j*t+k*s
    N=np.stack((bestvec,u,h),axis=1)
    norms=np.sqrt(np.sum(N*N,axis=0))
    lb=(np.min(x@N,axis=0)+np.min(y@N,axis=0))/np.maximum(norms,1.e-100)
    bound=max(0.,float(np.max(lb)))**2
    rx=np.max(np.sum((x-a)**2,axis=1))
    ry=np.max(np.sum((y-b)**2,axis=1))
    return bound,int(ry>rx),u
def polish(p,boxes,t):
    low,high=boxes.T
    coeff=[s.coef@p.W.T for s in p.s]
    deriv=[ch.chebder(c) for c in coeff]
    def fun(t):
        return p.R+sum(ch.chebval(x,c)/(1+s.k*x)**4 for x,c,s in zip(t,coeff,p.s))
    def jac(t):
        return np.column_stack([ch.chebval(x,d)/(1+s.k*x)**4-4.*s.k*ch.chebval(x,c)/(1+s.k*x)**5
                  for x,c,d,s in zip(t,coeff,deriv,p.s)])
    t=np.clip(t,low,high)
    if np.min(high-low)>1.e-12:
        result=least_squares(fun,t,jac=jac,bounds=(low,high),gtol=1.e-13,ftol=1.e-13,xtol=1.e-14,max_nfev=48)
        t=result.x
    return t,fun(t)

def enclose(p,pair,rtol=2.e-5,atol=5.e-10,limit=3000):
    boxes=np.array([s.interval(b) for s,b in zip(p.s,pair)])
    state=[control(s,b,p.W,.5*p.R) for s,b in zip(p.s,pair)]
    start=np.array([s.relative(s.b.anchor) for s in p.s])
    options=[np.clip(start,*boxes.T),boxes.mean(axis=1)]
    options.extend(np.array(t) for t in product(*boxes))
    def score(t):return p.R+p.W@sum(s.vector(u) for s,u in zip(p.s,t))
    best=min(options,key=p.surrogate)
    val=p.surrogate(best);g=score(best)
    for t in options[:2]:
        v,a=polish(p,boxes,t)
        if a@a<val:val=a@a;best=v;g=a
    counter=0;heap=[];LB=val
    def enqueue(state,box):
        nonlocal val,best,g,counter,LB
        lb,k,center=estimate(*state,g)
        counter+=1
        high=center@center
        if high<val:
            sample=box.mean(axis=1);s0=score(sample)
            if s0@s0<val:
                g=s0;val=g@g;best=sample
                v,h=polish(p,boxes,best)
                if h@h<val:val=h@h;g=h;best=v
        if lb<=val:
            heapq.heappush(heap,(lb,counter,k,state,box))
    enqueue(state,boxes)
    while heap and counter<limit:
        lower=heap[0][0]
        if val-lower<=atol+rtol*val:break
        lower,j,k,st,box=heapq.heappop(heap)
        mid=.5*(box[k,0]+box[k,1])
        for i,H in enumerate((L,R)):
            u=st.copy();u[k]=H@st[k]
            v=box.copy();v[k,1-i]=mid
            enqueue(u,v)
    LB=min(val,heap[0][0]) if heap else val
    # Direct value rather than a collapsed interpolated control point.
    branch=''.join(x.signs for x in pair)
    real=p.surrogate(best)
    require(abs(real-val)<5.e-10*max(1.,real),'primal residual')
    return dict(signs=branch,z=p.at(best),t=best,range=boxes,low=LB,predicted=real,
        gap=real-LB,boxes=counter,tolerance=atol+rtol*real,finished=bool(real-LB<=atol+rtol*real+1.e-12))
def all_arcs(p,**kw):
    results=[enclose(p,pair,**kw) for pair in product(*(s.b.intervals() for s in p.s))]
    return sorted(results,key=lambda d:d['predicted'])

def run():
    root=DATA/'J13';guard=Guard(root)
    records=[]
    for v in read(DATA/'J12/curves.json'):
        f=root/f"bound_{v['case']}.json"
        if f.exists():continue
        z=np.array(v['reference'])
        t=perf_counter();p=Product(z)
        q=p.surrogate([s.relative(s.b.anchor) for s in p.s])
        prev=v['branches'][0]['predicted']
        results=all_arcs(p)
        gap=results[0]['predicted']-min(d['low'] for d in results)
        info=dict(case=v['case'],anchor=q,alternating=prev,gap=gap,branches=results,seconds=perf_counter()-t)
        save(f,info)
        print(v['case'],round(q,8),round(prev,7),round(results[0]['predicted'],8),gap,
              sum(x['boxes'] for x in results),sum(not x['finished'] for x in results),round(info['seconds'],4),flush=True)
        require(results[0]['predicted']<=min(q,prev)+1.e-8,'lost anchor')
        guard.tick(v['case']+1,9)
if __name__=='__main__':run()

