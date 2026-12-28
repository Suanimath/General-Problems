"""Rational projection of the measured joint region on each physical axis."""
from r3_glass import *


def digest(x):return hashlib.sha256(x).hexdigest()


def chart(tag='r3oct4t',scale='1',fx=None):
    d=read('runs/'+tag+'.json')
    proof=read('runs/'+tag+'_proof.json')
    assert proof['file_sha256']==digest(Path('runs/'+tag+'.json').read_bytes())
    assert proof['key']==d['key']=='r3focus' and d['fixed_f_center']==101.
    x=exact(report('r3focus'))[:7]+[Q(101)]
    a,b=map(Q,proof['alpha'])
    s=Q(scale);r=s if fx==None else Q(fx)
    assert 0<=s<=1 and 0<=r<=1
    w=[Q(v)*a*s for v in d['extent'][:7]]+[Q(d['extent'][7])*b*r]
    spans=[]
    for j,row in enumerate(d['frame']):
        e=sum(abs(Q(t))*u for t,u in zip(row[:7],w[:7]))
        h=Q(row[-1])*w[-1]
        l=x[j]-e-max(h,0);u=x[j]+e-min(h,0)
        z=iv.bracket(l).pair()[0],iv.bracket(u).pair()[1]
        assert Q(z[0])<=l and Q(z[1])>=u
        spans.append(z)
    return np.ascontiguousarray(spans,dtype=np.float64)
