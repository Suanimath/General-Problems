"""Numerical representatives of sharp, supported positive pupil rules.

Use get(3), get(5), get(7) or get(7,pairs=5). A nonzero horizontal
coordinate represents both horizontal signs with combined weight. Apply
the same weights to the three wavelengths and subtract one colour-pooled
centroid per field. These tables are for search, not final scoring.
"""
from pathlib import Path
import math,numpy as np,json


def get(degree,pairs=6):
    if degree not in (3,5,7):raise ValueError(degree)
    d=(degree+1)//2
    r,w=np.polynomial.legendre.leggauss(d)
    t=(r+1)/2;w=w/2
    axis=np.column_stack((np.sqrt(t),np.zeros_like(t),w))
    if d==2:
        v=np.full(2,.5)
    elif d==3:
        # At t_2 and t_3 place a second conditional atom at y=0.
        b=t[-1]
        e=np.array([0.,3./8.*(b-.75)/(b-.5),3./(80.*b*b*(b-.5))])
        v=.5+2.*e
        s=.5/v
        t=np.r_[t,t[1:]];v=np.r_[v,0.,0.]
        w=np.r_[s*w,(1-s[1:])*w[1:]]
    else:
        rows=json.loads((Path(__file__).parent/'runs/r3exists7.json').read_text())['tests']
        row=next((r for r in rows if r['k']==pairs),None)
        if row is None:raise ValueError(pairs)
        n=pairs+row['m']
        p=np.array(row['x'])
        t,w,v=p[:n],p[n:2*n],np.r_[p[2*n:],np.zeros(row['m'])]
    rays=[]
    for a,b,h in zip(t,v,w):
        x,y=np.sqrt(a*(1.-b)),np.sqrt(a*b)
        if b==0.:rays.append([x,0.,h])
        else:rays.extend(([x,y,h/2.],[x,-y,h/2.]))
    return axis,np.array(rays)


def moments(a,degree):
    x,y,w=a.T
    t=x*x+y*y
    return np.array([(t**i*y**j)@w for j in range(degree+1)for i in range(degree+1-j)])


def validate(tag='r3pupilrules'):
    root=Path(__file__).parent/'runs'
    with np.load(root/'r3_pupil.npz')as p:
        frozen=p['nodes']
    result=[]
    for degree,k in ((3,0),(5,0),(7,6),(7,5)):
        a,b=get(degree,k)
        assert len(b)=={3:4,5:8,7:13}[degree]
        assert (b[:,2]>0.).all() and np.max((b[:,:2]**2).sum(1))<1.
        ideal=np.array([math.comb(j,j//2)/(2.**j*(i+1+j//2))if j%2==0 else 0.
                for j in range(degree+1)for i in range(degree+1-j)])
        m=moments(b,degree);n=moments(frozen,degree)
        ea=max(abs(moments(a,degree)[:degree+1]-ideal[:degree+1]))
        err=[float(ea),float(max(abs(m-ideal))),float(max(abs(n-ideal))),float(max(abs(m-n)))]
        assert max(err)<1.e-14
        cells=3*(len(a)+len(b)*2)
        result.append(dict(degree=degree,axis=a.tolist(),off=b.tolist(),cost=cells,errors=err))
        print(degree,len(a),len(b),cells,err)
    (root/(tag+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':validate()

