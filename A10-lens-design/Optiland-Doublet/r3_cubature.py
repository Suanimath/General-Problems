"""Positive quadrature for polynomial ray maps with rotational symmetry.

For the two off-axis fields use the invariants t=|q|^2 and q_y. The
on-axis field needs one representative per radius. The ten-point rule
fits all three fields times three colours into a single warp.
"""
from r3_shell import *
from math import comb
from fractions import Fraction as Q


def pair(r,v,w):
    assert 0<=v<1 and w>0.
    x=np.sqrt(r*(1.-v));y=np.sqrt(r*v)
    if v==0.:return [[x,0.,w]]
    return [[x,y,w/2],[x,-y,w/2]]


def rule(n):
    assert n in (2,3,4)
    z,p=np.polynomial.legendre.leggauss(n)
    r=.5*(z+1);p=.5*p
    axis=np.column_stack((np.sqrt(r),0.*r,p))
    if n>2:
        # Raise an angular moment on just two rings, matching both the
        # unweighted and the first t-weighted integral of that moment.
        j=n-1
        b=np.array([1./(j+1),1./(j+2)])/(8 if n==3 else 32)
        d=np.zeros(n)
        d[-2:]=np.linalg.solve(np.vstack([p[-2:]*r[-2:]**m for m in (j,j+1)]),b)
    ray=[]
    for k,(t,w)in enumerate(zip(r,p)):
        if n==2:
            ray+=pair(t,.5,w)
        elif n==3:
            u=.5+2*d[k];mass=.5/u
            if mass<1.:ray+=pair(t,0.,w*(1.-mass))
            ray+=pair(t,u,w*mass)
        elif d[k]==0.:
            ray+=pair(t,0.,w/3.)+pair(t,.75,w*2/3.)
        else:
            B=8.*(d[k]-1./32.)
            v=.5*(B+np.sqrt(B*B+.5))
            u=-.125/v
            ray+=pair(t,.5+u,w*v/(v-u))+pair(t,.5+v,w*(-u)/(v-u))
    return axis,np.array(ray)


def lower():
    # With at most seven reflection-symmetric off-axis nodes, five or
    # more different radii leave at most two pairs with y nonzero.
    # Their t values must be Gaussian for the weight t on [0,1].
    a,b=Q(6,5),Q(3,10)
    s=[Q(1,2),Q(1,3)]
    for k in range(3):s.append(a*s[-1]-b*s[-2])
    assert all(s[j]==Q(1,j+2)for j in range(4))
    s=[(a*s[0]-s[1])/b]+s
    h=[Q(1,j+1)-Q(2,3)*v for j,v in enumerate(s)]
    A,B,C,D,E=[h[i]-h[i+1]for i in range(5)]
    det=A*C*E+2*B*C*D-C**3-A*D**2-E*B**2
    assert det==Q(-1,1166400)
    return dict(residual_moments=list(map(str,h)),determinant=str(det))


def exactness(n):
    u,v=rule(n)
    t=(v[:,:2]**2).sum(1);y=v[:,1];err=[]
    assert np.all(v[:,2]>0) and np.all(t<1.)and len(v)=={2:4,3:8,4:14}[n]
    for k in range(2*n):
        for j in range(2*n-k):
            f=0. if j%2 else comb(j,j//2)/2.**j/(k+j//2+1)
            err.append(abs(float((t**k*y**j)@v[:,2])-f))
        err.append(abs((u[:,0]**(2*k))@u[:,2]-1./(k+1)))
    assert max(err)<5.e-15
    return dict(n=n,axis=len(u),off=len(v),slots=3*(len(u)+2*len(v)),moment_error=max(err),
                nodes=v.tolist(),on_axis=u.tolist())


def normal(x,g,n,curved=False):
    if curved:
        from r3_curved import values as evaluate
    else:evaluate=values
    if n in (2,3,4):a,b=rule(n)
    else:a=b=small(*n) if n else grid(5)[0][1:-2].copy()
    u=canonical(evaluate(x,g,a)[:1],a)
    v=canonical(evaluate(x,g,b)[1:],b)
    p=np.vstack((u,v))*1.e3
    return p.T@p


def run(tag='r3cubature'):
    doc=dict(checks=[exactness(n)for n in (2,3,4)],lower=lower(),cases=[])
    for entry in read('runs/r3lastangle.json'):
        key=entry['key']
        x,p,s=load(key);g=G[p];assert s==10
        ref=normal(x,g,None)
        assert abs(ref[0,0]/400.-report(key)['score'])<1.e-9
        scale=np.sqrt(np.diag(ref))
        row=dict(key=key,exact=ref[0,0]/400.,trials=[])
        for n in (2,3,4,(3,3),(5,4)):
            A=normal(x,g,n)
            d=(A-ref)/scale[:,None]/scale[None,:]
            row['trials'].append(dict(n=n,score=A[0,0]/400.,relative=abs(float(d[0,0])),max_error=np.max(abs(d)),
               slope=np.max(abs(d[1:,0]))))
        doc['cases'].append(row)
        print(key,[round(z['relative'],10)for z in row['trials']])
    out=[]
    for trials in zip(*[k['trials']for k in doc['cases']]):
        q=np.array([[r[k]for k in ('relative','slope','max_error')]for r in trials])
        out.append(dict(n=trials[0]['n'],median=np.median(q,axis=0).tolist(),maximum=q.max(axis=0).tolist()))
    doc['errors']=out
    print('medians',[a['median'][0]for a in out])
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

