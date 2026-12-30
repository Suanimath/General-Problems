"""Certify global positivity on the remaining projective 4-cube.

Take y = rho * u, one |u_i|=1. Complete a square involving all
non-focal linear coefficients (do not penalise positive F motion).
After dividing by rho^2, each orthant is a power polynomial with
one normalized radius and only three independent angular parameters.
Round down every power coefficient BEFORE converting to Bernstein form.
Every Bernstein basis function is nonnegative on the unit cube.
"""
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import hashlib,math,sys,json,time
import numpy as np
def read(tag):
    return json.load(open('runs/'+tag+'.json'))
def hashf(tag):return hashlib.sha256(Path('runs/'+tag+'.json').read_bytes()).hexdigest()
def dn(v):
    a=math.nextafter(float(v),-math.inf)
    assert Q(a)<=v
    return a
def splits(t,k):
    v=t.swapaxes(0,k)
    a,b=np.empty_like(v),np.empty_like(v)
    n=len(v)
    for j in range(n):
        a[j]=v[0]
        b[-1-j]=v[-1]
        if len(v)>1:v=np.nextafter((v[:-1]+v[1:])*.5,-np.inf)
    return a.swapaxes(0,k),b.swapaxes(0,k)
def cover(tensor,maximum=36,limit=25000):
    m=0;c=0;lower=math.inf;axes=[0]*4
    stack=[(0,tensor)]
    while stack:
        depth,t=stack.pop()
        lo=t.min()
        c+=1
        m=max(m,depth)
        if lo>0.:
            lower=min(lower,lo)
            continue
        if depth>=maximum or c>limit or np.min(t[::t.shape[0]-1,::t.shape[1]-1,::t.shape[2]-1,::t.shape[3]-1])<0:
            return False,c,depth,float(lo),axes
        k=max(range(4),key=lambda j:np.max(np.abs(np.diff(t,2,axis=j))))
        axes[k]+=1
        a,b=splits(t,k)
        stack.extend([(depth+1,a),(depth+1,b)])
    return True,c,m,float(lower),axes

def convert(t):
    # b_i=sum_{j<=i} a_j C(i,j)/C(d,j). For j<=i nonnegative factors.
    # Discarded coefficients have j>i and are multiplied by exactly zero.
    for k in range(4):
        v=t.swapaxes(0,k)
        y=np.zeros_like(v);d=len(v)-1
        for i in range(d+1):
            for j in range(i+1):
                rat=Q(math.comb(i,j),math.comb(d,j))
                a,b=dn(rat),-dn(-rat)
                z=np.minimum(v[j]*a,v[j]*b)
                y[i]=np.nextafter(y[i]+np.nextafter(z,-np.inf),-np.inf)
        t=y.swapaxes(0,k)
    return t
def run(tag='d5_poly6',arb='d5_cartesian',dst='d5_polar',size='1'):
    start=time.monotonic()
    p=read(tag);q=read(arb)
    for f in ('center','ceiling','key','rays'):assert p[f]==q[f],f
    assert p['sampling_step']==1 and p['rays']==9216 and p['frame']==np.eye(4).tolist()
    assert Q(p['center'][2])==Q(1,101) and q['tests'][0]['t']==[0.,0.,0.,0.]
    a=Q(q['tests'][0]['objective'][0])
    assert a>0 and Q(p['enclosure'][0][0])<=a<=Q(p['enclosure'][0][1])
    data={tuple(e):list(map(Q,c))for e,c in zip(p['labels'],p['enclosure'])}
    e=np.eye(4,dtype=int)
    linear=[max(map(abs,data[tuple(t)]))for t in e]
    assert data[tuple(e[2])][0]>0
    linear[2]=Q(0)
    penalty=sum(x*x for x in linear)/(4*a)
    L=Q(size);K=p['degree']
    assert 0<L<=1
    log=[]
    # coefficients of rho, u_j in [0,1], [0,L] for physical t
    for i in range(4):
        for j,sgn in enumerate(product([-1,1],repeat=3)):
            signs=sgn[:2]+(1,)+sgn[2:]
            cube={}
            for powers,(lo,hi)in data.items():
                d=sum(powers)
                if d<2:continue
                if d==2 and 2 in powers:lo-=penalty;hi-=penalty
                s=math.prod(u**v for u,v in zip(signs,powers))
                aq=(lo if s>0 else -hi)*L**(d-2)
                index=(d-2,)+powers[:i]+powers[i+1:]
                assert index not in cube
                cube[index]=aq
            cube[K-1,0,0,0]=-Q(p['error'])*L**(K-1)
            tens=np.zeros((K,K+1,K+1,K+1))
            for key,entry in cube.items():tens[key]=dn(entry)
            ok,count,dep,low,axes=cover(convert(tens))
            log.append(dict(axis=i,signs=signs,ok=ok,count=count,depth=dep,lower=low,splits=axes))
        print(i,'pass',sum(row['ok']for row in log[-8:]),'subdomains',sum(v['count']for v in log[-8:]),flush=True)
    stats=dict(model=tag,model_hash=hashf(tag),direct=arb,direct_hash=hashf(arb),radius=str(L),loss=float(penalty),proved=all(z['ok']for z in log),
        lower=min(x['lower'] for x in log),max_depth=max(x['depth']for x in log),cells=sum(x['count']for x in log),elapsed=time.monotonic()-start)
    print(stats,flush=True)
    stats['charts']=log
    Path('runs/'+dst+'.json').write_text(json.dumps(stats,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])

