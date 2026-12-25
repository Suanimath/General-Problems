"""C18. Positive-polynomial witness over every field, not a field-point test."""
from errors import *
from flint import arb_mat
from functools import lru_cache
from time import perf_counter

@lru_cache(maxsize=8)
def dct_matrix(m):
    c=[(A.pi()*j/m).cos() for j in range(2*m)]
    def weight(k):return A(1)/2 if k==0 or k==m else A(1)
    return arb_mat([[c[(i*j)%(2*m)]*weight(i)*weight(j)*2/m for j in range(m+1)] for i in range(m+1)])

def add(a,b,factor=1):
    c=[A(0)]*max(len(a),len(b))
    for i,x in enumerate(a):c[i]=x
    for i,x in enumerate(b):c[i]+=factor*x
    return c
def mult(a,b):
    c=[A(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            v=x*y/2
            c[i+j]+=v;c[abs(i-j)]+=v
    return c
def scale(a,q):return [x*q for x in a]
def sq(a):return mult(a,a)
def get_bounds(name):
    waves=[]
    limits=[]
    for j in range(3):
        e,lim,raw=inspect(name,j)
        limits.append(lim)
        grid=raw['moments']
        ab=[[A(l).union(A(h))/(1<<55) for l,h in row] for row in grid]
        m=len(ab)-1
        must(m==raw['mesh'][2]>=4*raw['degree'][2],'field degree of area-weighted square')
        mat=dct_matrix(m)*arb_mat(ab)
        p=list(map(list,zip(*mat.tolist())))
        for i in range(3):
            p[i][0]+=A(0,e[i].upper())
        waves.append(p)
    F,B,G=[scale(add(add(waves[0][i],waves[1][i]),waves[2][i]),A(1)/3) for i in range(3)]
    N=add(mult(G,F),sq(B),-1)
    return dict(F=F,B=B,G=G,N=N,D=sq(F),limits=limits)

@lru_cache(maxsize=3)
def cosine(m):return [(A.pi()*i/m).cos() for i in range(2*m)]
def positive(p,m=2048,keep=90):
    # For each fixed choice of coefficients, interpolate p(cos(theta)) linearly.
    # A uniform bound on the second derivative controls the gaps. High-order
    # tails go into the margin. Evaluation itself uses certified trig values.
    c=cosine(m)
    d2=sum(abs(x).upper()*k*k for k,x in enumerate(p[:keep]))
    interpolation=(A.pi()/m)**2*d2/8
    tail=sum((abs(u).upper() for u in p[keep:]),A(0))
    values=[sum(x*c[(i*k)%(2*m)] for k,x in enumerate(p[:keep])).lower() for i in range(m+1)]
    minimum=min(values)
    lower=minimum-interpolation-tail
    return dict(ok=bool(lower>0),lower=lower,at_nodes=minimum,tail=tail,interpolation=interpolation,
                cells=m,retained=min(len(p),keep),degree=len(p)-1)

def endpoint(d,edge):
    # cos(0)=1 -> t=1. cos(pi)=-1 -> t=0.
    def ev(v):return sum(x if edge or i%2==0 else -x for i,x in enumerate(v))
    f,b,g=map(lambda k:ev(d[k]),('F','B','G'))
    must(g/f-(b/f)*(b/f)>0 and f>0,'positive endpoint')
    return dict(rms_um=1000*(g/f-(b/f)*(b/f)).sqrt(),
               area_mm2=A.pi()*f*((A.pi()/9).cos() if edge else A(1)),centroid_error_mm=b/f)

def prove(a,b,rms='0.00362',flux='0.000019999',m=2048):
    g=A(rms);q=A(flux)
    must(0<g<1 and q>=0,'gain thresholds')
    p0=mult(a['N'],b['D'])
    p1=mult(b['N'],a['D'])
    def test(p):return positive(p,m)
    predicates=dict(F0=test(a['F']),F1=test(b['F']),N0=test(a['N']),N1=test(b['N']),
        R=test(add(scale(p0,(1-g)**2),p1,-1)),flux=test(add(b['F'],a['F'],-(1+q))))
    for d,upper,tag in ((a,'26.4696','reference'),(b,'26.3734','protected')):
        predicates[f'worst_{tag}']=test(add(scale(d['D'],(A(upper)/1000)**2),d['N'],-1))
    return dict(rms_gain=rms,area_gain=flux,positive=predicates,
        ok=all(v['ok'] for v in predicates.values()),
        endpoints={name:dict(axis=endpoint(d,False),edge=endpoint(d,True)) for name,d in
                   [('reference',a),('protected',b)]})
def main():
    out=FOLDER/'enclosures'
    guard=Guard(out)
    t=perf_counter()
    a,b=map(get_bounds,('reference','protected'))
    guard.tick(1,2)
    res=prove(a,b)
    res.update(cases=[a['limits'],b['limits']],seconds=perf_counter()-t)
    save(out/'continuous.json',serial(res))
    for key,item in res['positive'].items():
        print(key,item['ok'],*(f"{float(item[k]):.5g}" for k in ('lower','at_nodes','tail','interpolation')))
    print(serial(res['endpoints']))
    guard.tick(2,2,True)
    must(res['ok'],'continuous comparison failed')
if __name__=='__main__':main()
