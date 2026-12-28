"""An inverse chart in all three internal momenta. With two prescribed
on-axis moments, the three spacings lie on a line; field moments then form
a rational conic. No division by momentum or total-track budget is used.
"""
from r3_targets import forms,det
from r3_glass import *
from r3_bridge import chart,build
from r3_moments import surfaces
from numpy.polynomial import polynomial as poly


def matrices(n,m,q,x,r,v):
    (O,L,N,W),bias=forms(n,m,q,x,r,v)
    O,L,N,W=map(np.asarray,(O,L,N,W))
    H=L+N+W;B=N+W
    A=np.column_stack((x*H,r*B,v*W))
    return O,H,B,W,A,bias


def moments(M,y,h):
    O,H,B,W,T,bias=M
    x,r,v=y;E,g,U=h
    a=1+x*E;b=a+r*g;A=b+v*U
    k=H+T@h
    num=b*E*k+b*g*B+U*(a+v*g)*W
    p=O+k;z=num/(a*b);z[1]+=bias
    return p,z,(a,b,A)


def direct(n,m,q,x,r,v,E,g,U):
    a=1+x*E;b=a+r*g;A=b+v*U
    c=(x/(1-n),(r-x)/(n-1)/a,(r-v)/(m-1)/b,-(v+1)/(m-1)/A)
    t=(E*n,g,U*m,A)
    I,w,P,shift,y,p=surfaces(c,t,n,m)
    d=np.array([-x/n,x/n-r,q*(r-v/m),q*(1+v/m)])
    S,C,L=(I.T@(w[:,None]*I))[np.triu_indices(2)]
    Z,R=d@np.array(y)
    return np.array([Z,S]),np.array([R,C]),L,P


def line(M,axial):
    O,H,B,W,T,bias=M
    d=axial-O-H
    null=np.array([det(T[:,j],T[:,k])for j,k in ((1,2),(2,0),(0,1))])
    t=np.argmax(abs(null))
    if null[t]==0:return None,None
    j,k=(t+1)%3,(t+2)%3
    p=np.zeros_like(null)
    p[j]=det(d,T[:,k])/null[t];p[k]=det(T[:,j],d)/null[t]
    return p,null/null[t]


def conic(M,y,target,p,h):
    O,H,B,W,T,bias=M
    axial,field=target
    x,r,v=y;K=axial-O;t=field.copy();t[1]-=bias
    V=np.zeros((2,3),dtype=p.dtype)
    E,g,U=np.stack((p,h),axis=-1)
    a=x*E;a[0]+=1;b=a+r*g
    D=np.convolve(a,b)
    for j in range(2):
        V[j]=np.convolve(b,E*K[j]+g*B[j])+np.convolve(U,a+v*g)*W[j]-t[j]*D
    return V,D


def deriv(V,D,weights):
    # derivative of sum_j w_j (V_j /D)^2: the cubic terms in V'D -VD'
    # cancel, so the result has degree <=4 after multiplying by D^3 / 2.
    a,b,c=D
    out=np.zeros(5,dtype=V.dtype)
    for w,(x,y,z)in zip(weights,V):
        k=np.array([y*a-b*x,2*(z*a-c*x),z*b-c*y])
        out+=w*np.convolve([x,y,z],k)
    return out


def exact():
    rng=np.random.default_rng(296536)
    counts=dict(tested=0,nonsingular=0,zero_x=0,zero_r=0,zero_v=0,zero_g=0,all_flat=0)
    degree=np.zeros(6,int);nz=np.zeros(3,int)
    for j in range(1850):
        n,m,q=[Q(int(k),100)for k in rng.integers(142,215,3)]
        x,r,v=[Q(int(k),100)for k in rng.integers(-340,341,3)]
        E,g,U=[Q(int(k),100)for k in rng.integers(2,151,3)]
        q*=Q(2,5)
        if j%7==0:x=Q(0)
        if j%7==1:r=Q(0)
        if j%7==2:v=Q(0)
        if j%7==3:g=Q(0)
        if j%7==4:x=r=v=Q(0)
        if j%7==5:r=x
        M=matrices(n,m,q,x,r,v)
        y=np.array([x,r,v]);u=np.array([E,g,U])
        try:K,F,_=moments(M,y,u);C,T,_,_=direct(n,m,q,*y,*u)
        except ZeroDivisionError:continue
        assert np.array_equal(C,K)and np.array_equal(F,T)
        counts['tested']+=1
        for key,z in zip(('zero_x','zero_r','zero_v','zero_g','all_flat'),(x,r,v,g,abs(x)+abs(r)+abs(v))):
            if not z:counts[key]+=1
        p,h=line(M,K)
        if h is None:continue
        l=np.argmax(abs(h));t=(u[l]-p[l])/h[l]
        assert np.array_equal(p+t*h,u)
        counts['nonsingular']+=1;nz[int(np.flatnonzero(h==1)[0])]+=1
        target=F+np.array([Q(4,569),Q(-5,91)])
        V,D=conic(M,y,(K,target),p,h)
        w=np.array([Q(95,2),Q(2,9)])
        g1=deriv(V,D,w)
        degree[max([i+1 for i,a in enumerate(g1)if a]+[0])]+=1
        for val in (t,Q(1,49),Q(-6,7)):
            d=poly.polyval(val,D)
            if not d:continue
            cu=p+val*h
            A,B,_,_=direct(n,m,q,*y,*cu)
            s=B-target
            a=np.array([poly.polyval(val,v)for v in V])
            assert np.array_equal(A,K)and np.array_equal(a,s*d)
            b=V[:,1]+2*val*V[:,2];z=D[1]+2*val*D[2]
            assert sum(w*s*(d*b-z*a)) *d ==poly.polyval(val,g1)
    assert min(counts.values())>0 and min(nz)>0
    print(counts,degree,nz)
    return dict(**counts,degree_plus_one=degree.tolist(),pivots=nz.tolist())


def catalogue():
    rows=[]
    for obj in read('runs/r3targets.json')['fixtures']:
        i=load(obj['key'])[1];n,m,q=obj['indices']
        y=np.array(obj['momenta']);M=matrices(n,m,q,*y)
        z=chart(obj['key'],None);c,t=build(z,G[i]);u=t[:3]/(z[-1]*np.array([n,1.,m]))
        axial,field,_=moments(M,y,u)
        assert np.max(abs(np.r_[axial,field]-np.ravel(obj['targets'])))<1.e-10
        p,h=line(M,axial);a=int(np.argmax(abs(h)))
        s=(u[a]-p[a])/h[a]
        assert np.max(abs(p+s*h-u))<1.e-10
        C,D=conic(M,y,(axial,field),p,h)
        stage=deriv(C,D,[1.,1.])
        if not np.max(abs(stage))>0.:raise ValueError("flat field curve")
        untrimmed=poly.polyroots(stage)
        # A nearly collimated glass can send three roots many orders
        # of magnitude away. Use reciprocal roots as well and polish
        # candidates on the original polynomial, with no degree cutoff.
        span=max(1.,max(abs(u)))
        norm=stage*span**np.arange(5)
        recip=poly.polyroots(norm[::-1])
        near=span/recip[abs(recip)>.25]
        candidates=untrimmed.copy()
        solved=np.r_[candidates[abs(candidates)<4*span],near].astype(complex)
        for it in range(4):
            z=poly.polyval(solved,stage);w=poly.polyval(solved,poly.polyder(stage))
            trial=solved-np.divide(z,w,out=np.zeros_like(z),where=w!=0)
            keep=abs(poly.polyval(trial,stage))<abs(z)
            solved[keep]=trial[keep]
        candidates=solved
        err=float(np.min(abs(candidates-s)))
        print(obj['key'],s,err,np.max(abs(C@np.r_[1.,s,s*s])))
        assert err<1.e-6
        rows.append(dict(key=obj['key'],pivot=a,abscissa=s,nearest=err,
             unscaled_nearest=float(np.min(abs(untrimmed-s))),used_degree=len(poly.polytrim(stage))-1,
             roots=[[float(x.real),float(x.imag)]for x in candidates]))
    return rows


if __name__=='__main__':
    content=dict(rational=exact(),cases=catalogue())
    Path('runs/r3line.json').write_text(json.dumps(content,indent=2)+'\n')

