"""Simultaneous stationary search in the two thicknesses.

The analytic objective is a sum of squares of rational signals. Work on
rectangles with h>0 and nonzero exit height only. The floating Bernstein
sieve is a root proposal, not an interval certificate of all roots.
"""
from d5_weld import *
from scipy.optimize import root,minimize
from numpy.polynomial.polynomial import polyval,polyroots
import itertools
def system(L,Q,B,v):
    # V(h,k) / [h^3 (B+vk)] is the modal signal vector.
    N=np.zeros((5,3,8));N[:,0,:]=B*L;N[:,1,:]=v*L;N[3]+=Q
    A=(np.arange(5)[:,None]-3)*L
    C=np.array([B*Q[1]-v*Q[0],2*B*Q[2],v*Q[2]])
    P=np.zeros((9,3));S=np.zeros((5,5))
    for j in range(5):P[j:j+5,:]+=N@A[j]
    for k in range(3):S[:,k:k+3]+=N@C[k]
    return P,S,N
def convert(n,a,b):
    # Bernstein matrix for a polynomial written at the origin.
    g=np.array([[math.comb(j,i)*a**(j-i)*(b-a)**i if i<=j else 0. for j in range(n+1)]for i in range(n+1)])
    c=np.array([[math.comb(i,j)/math.comb(n,j) if j<=i else 0. for j in range(n+1)]for i in range(n+1)])
    return c@g
def transform(P,box):
    return convert(P.shape[0]-1,*box[0])@P@convert(P.shape[1]-1,*box[1]).T
@lru_cache(None)
def split_matrix(d):
    # de Casteljau at one half
    a=np.zeros((d+1,d+1))
    for i in range(d+1):
        for j in range(i+1):
            a[i,j]=math.comb(i,j)*.5**i
    return a,a[::-1,::-1]
def children(v,k):
    m=split_matrix(v.shape[k]-1)
    if k==0:return [np.einsum('ij,jkl->ikl',a,v)for a in m]
    return [np.einsum('ij,kjl->kil',a,v)for a in m]
def crossings(A,B,box,depth=10,cap=6000):
    # Elevate degrees so both equations use one common basis. A root is
    # possible only if (0,0) belongs to the hull of the paired coefficients.
    shape=[max(a,b)for a,b in zip(A.shape,B.shape)]
    if min(np.max(abs(A)),np.max(abs(B)))<=0.:return [],0,True
    def norm(q):
        s=np.zeros(shape);s[:len(q),:q.shape[1]]=q/np.max(abs(q));return transform(s,box)
    v=np.stack([norm(A),norm(B)],axis=-1)
    results=[];count=0
    sub=[(v,np.array(box),0)]
    while sub:
        t,u,d=sub.pop()
        count+=1
        X=t.reshape(-1,2)
        tol=2.e-13*np.max(abs(v))
        if np.any(X.min(0)>tol)or np.any(X.max(0)<-tol):continue
        # Test two oblique directions, normal to changes along the axes.
        r=t[-1,-1]-t[0,0];s=t[0,-1]-t[-1,0]
        M=np.array([[r[1]-s[1],r[1]+s[1]],[s[0]-r[0],-r[0]-s[0]]])
        A1=X@M
        slack=tol*(abs(M).sum(0)+1.e-30)
        if np.any(A1.min(0)>slack)or np.any(A1.max(0)<-slack):continue
        if d>=2*depth:
            results.append(u.mean(axis=1));continue
        k=d%2;mid=u[k].mean()
        for j,z in enumerate(children(t,k)):
            h=u.copy();h[k,1-j]=mid
            sub.append((z,h,d+1))
        if count>cap:return results,count,True
    return results,count,False
def univ(p,interval):
    if not np.isfinite(p).all()or np.max(abs(p))<1.e-28:return []
    ans=[]
    for a in polyroots(p):
        if abs(a.imag)<1.e-5 and interval[0]<=a.real<=interval[1]:
            ans.append(float(a.real))
    return ans
def stationary(L,Q,B,v,box,depth=10):
    P,S,N=system(L,Q,B,v)
    seeds,cnt,trunc=crossings(P,S,box,depth)
    pts=list(itertools.product(*box));labs=['corner']*4
    for z in box[0]:
        for b in univ(polyval(z,S),box[1]):
            pts.append((z,b));labs.append('k')
    for z in box[1]:
        for a in univ(polyval(z,P.T),box[0]):
            pts.append((a,z));labs.append('h')
    D=np.arange(5);E=np.arange(3)
    def calc(z,grad=False):
        x,y=z;inv=1./(B+v*y)
        r=(x**(D-3))@L+(y**E)@Q*inv
        if not grad:return r@r
        s=((D-3)*x**(D-4))@L
        t=(Q[1]+2*y*Q[2]-v*inv*((y**E)@Q))*inv
        return np.array([s@r,t@r])
    dom=np.array(box)
    for seed in seeds:
        v0=root(lambda q:calc(q,True),seed,tol=1.e-11)
        if not np.all(np.isfinite(v0.x)):continue
        z=v0.x
        if (z<dom[:,0]-1.e-7).any()or(z>dom[:,1]+1.e-7).any():continue
        if np.linalg.norm(v0.fun)>1.e-6 or max(abs(z-seed)/(dom[:,1]-dom[:,0]))>.08:continue
        pts.append(tuple(z));labs.append('both')
    p=np.array(pts)
    ix=np.unique(p.round(8),axis=0,return_index=True)[1]
    vals=np.array([calc(z)for z in p[ix]])
    key=np.argsort(vals)
    return vals[key],p[ix[key]],np.array(labs)[ix[key]],cnt,trunc
def region(M,h,k,i,ymin=.55):
    B,b,u,v,f,z=M
    if min(h,k,B)<=.01 or abs(v)<.01:return
    a=max(2.0001/G[i[0],1]/h,.085)
    bmax=min(2.5,(b-1.e-4*v)/h)if v>0 else 2.5
    if v<0:a=max(a,(b-1.e-4*v)/h)
    c=max(2.0001/G[i[1],1]/k,.08);d=3.
    if z>0:c=max(c,(ymin-B)/(z*k))
    if z<0:d=min(d,(ymin-B)/(z*k))
    if min(B+z*k*c,B+z*k*d)<ymin-1.e-7 or a>=bmax or c>=d:return
    return [[a,bmax],[c,d]]
def frombase(x,i,s,bias,depth=10):
    M,h,k=frame(x,i);M,h,k=M[0],h[0],k[0]
    box=region(M,h,k,i)
    if box is None:return
    L,Q=fitpowers(M,h,k,i)
    L[3]+=bias
    vals,pts,labs,cnt,trunc=stationary(L,Q,M[0],M[5]*k,box,depth)
    I=np.tile(i,(len(pts),1))
    z=join(M,h*pts[:,0],k*pts[:,1],I)
    a=coordinates(z,I)+bias
    loss=np.sum(a*a,axis=1)
    if np.max(abs(loss-vals)/np.maximum(.001,vals))>5.e-5:return
    return z,vals,pts,labs,cnt,trunc
def test(tag='d5_cells',src='d5_match',count='80'):
    rng=np.random.default_rng(580334)
    tic=time.monotonic();d=np.load('models/'+src+'.npz')
    base=json.load(open('runs/'+src+'.json'))
    charts={r['frame']:np.array(r['e1'])-np.array(r['e0']) for r in base['keys']}
    rows=[];calls=[];data=[];fails=0;bad=0
    idx=np.arange(len(d['z']))
    if int(count)>0:idx=rng.choice(idx,min(len(idx),int(count)),replace=False)
    for j in idx:
        x,i,s,a=(d[t][j]for t in ['z','I','s','group'])
        bias=charts[a//4]*[0.,1.,.5,1.3][a%4]
        try:o=frombase(x,i,s,bias)
        except (FloatingPointError,ArithmeticError,AssertionError,ValueError):
            fails+=1;continue
        if o is None:fails+=1;continue
        X,r,p,labels,cnt,trunc=o
        if trunc:bad+=1
        info=dict(row=int(j),roots=len(p),interior=int(sum(labels=='both')),best=p[0].tolist(),boundary=str(labels[0]),
            original=float(d['R'][j,1]),new=float(r[0]),tests=cnt,truncated=trunc)
        rows.append(info)
        if len(rows)%100==0:print(len(rows),'elapsed',time.monotonic()-tic,flush=True)
        if len(rows)<=36:
            M,h,k=frame(x,i);b=region(M[0],h[0],k[0],i)
            L,Q=fitpowers(M[0],h[0],k[0],i);L[3]+=bias
            def loss(y):
                T=evaluate5(L,Q,M[0],k[0],y[:1],y[1:])[0]
                return T@T
            vals=[minimize(loss,rng.uniform(*np.array(b).T),bounds=b,method='L-BFGS-B',options={'ftol':1.e-14}).fun for t in range(5)]
            calls.append([r[0],min(vals),max(vals)])
        take=[0]+([np.flatnonzero(labels=='both')[0]]if labels[0]!='both'and np.any(labels=='both')else[])
        for t in take:data.append((X[t],i,s,a,j,r[t],p[t]))
    X,I,S,grp,srcrows,vr,pt=map(np.array,zip(*data))
    print('candidates',len(X),'source',len(rows),'interior',sum(t['interior']for t in rows),'failed',fails,'truncated',bad)
    y=np.array(calls);print('difference over L-BFGS',max(y[:,0]-y[:,1]),'min',min(y[:,0]-y[:,1]),'sec',time.monotonic()-tic,flush=True)
    stats=dict(src=src,seed=580334,observations=rows,failed=fails,truncated=bad,lbfgs=calls,elapsed=time.monotonic()-tic)
    assert not Path('models/'+tag+'.npz').exists()
    np.savez_compressed('models/'+tag+'.npz',z=X,I=I,s=S,group=grp,srcrows=srcrows,cost=vr,pt=pt)
    Path('runs/'+tag+'.json').write_text(json.dumps(stats,indent=1)+'\n')
if __name__=='__main__':test(*sys.argv[1:])

