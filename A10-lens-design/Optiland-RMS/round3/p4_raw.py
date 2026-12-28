"""Damped Lagrangian Gauss--Newton with hard optical catalogue polytopes.

Independent material axes are an *affine* transformation of F,d,C raw
indices. Use the old h coordinates only at the ray/derivative interface,
including their exact Jacobian. Every accepted trial is checked against the
original material hull. A relaxed glass is never a score.
"""
from p4_index import *
from q4_tune import dual
from scipy.linalg import cho_factor,cho_solve
from f4_kkt import grid
from scipy.spatial import cKDTree

B=np.array([[0.,-8.,0.],[80.,0.,-80.],[675.,-2250.,1575.]])
BI=np.linalg.inv(B)
V=G@B.T
ordinary=tuple(catalogue[qc.h[catalogue,2]>-.30].tolist())
def raw(x):
    v=x.copy()
    v[25:]=(qc.inverse(x[25:].reshape(6,3))@B.T).ravel()
    return v
def optical(v):
    x=v.copy()
    g=v[25:].reshape(6,3)@BI.T
    x[25:]=qc.coord(g).ravel()
    return x
def chain(v):
    # dh/dv. The geometry in both routines is scaled by paraxial power.
    a,b,c=v[25:].reshape(6,3).T
    nd=-a/8.
    jac=np.zeros((6,3,3))
    jac[:,0,0]=2.5/(nd*nd)
    jac[:,1,0]=50.*b/640./(nd-1.)**2
    jac[:,2,0]=1350.*c/18000./(nd-1.)**2
    jac[:,1,1]=50./80./(nd-1.)
    jac[:,2,2]=1350./2250./(nd-1.)
    return jac
def pullback(M,v):
    J=M[1:].copy()
    J[25:]=np.einsum('kij,kim->kjm',chain(v),J[25:].reshape(6,3,-1)).reshape(18,-1)
    return J
def scopes(I,locked=(0,1),ordinary_only=False):
    return tuple((int(i),)if j in locked else (ordinary if ordinary_only else allids)for j,i in enumerate(I))
def exact(I):return tuple((int(i),)for i in I)


@lru_cache(1500)
def support(group):
    g=V[np.asarray(group)]
    if len(g)==1:return np.r_[np.eye(3),-np.eye(3)],np.r_[g[0],-g[0]],None,None
    a,b=hull3(group)
    normal=a@BI
    normal/=np.linalg.norm(normal,axis=1,keepdims=True)
    off=(g@normal.T).max(axis=0)
    center=g.mean(axis=0)
    _,s,t=np.linalg.svd(g-center,full_matrices=(len(g)<3))
    rank=np.sum(s>1.e-10)
    if rank==3:
        tri=ConvexHull(g).simplices
        edge=np.unique(np.sort(np.vstack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[0,2]]]),axis=1),axis=0)
    elif rank==2:
        hull=ConvexHull((g-center)@t[:2].T)
        edge=hull.simplices
        tri=np.column_stack((np.full(len(edge),hull.vertices[0]),edge))
    else:
        r=g@t[0]
        edge=np.array([[r.argmin(),r.argmax()]])
        tri=np.zeros((0,3),int)
    return normal,off,g[tri],g[edge]

def closest(v,group):
    if len(group)==1:return V[group[0]].copy()
    A,b,tri,edge=support(group)
    if max(A@v-b)<2.e-13:return v.copy()
    a=edge[:,0];x=edge[:,1]-a
    coeff=np.einsum('ij,ij->i',v-a,x)/np.einsum('ij,ij->i',x,x)
    pts=a+x*np.clip(coeff,0.,1.)[:,None]
    if len(tri):
        a=tri[:,0];x=tri[:,1]-a;y=tri[:,2]-a
        c=np.cross(x,y)
        sq=np.einsum('ij,ij->i',c,c)
        su=np.einsum('ij,ij->i',np.cross(v-a,y),c)
        sv=np.einsum('ij,ij->i',np.cross(x,v-a),c)
        ok=(sq>1.e-32)&(su>=0.)&(sv>=0.)&(su+sv<=sq)
        if np.any(ok):
            pts=np.vstack((pts,a[ok]+(su[ok]/sq[ok])[:,None]*x[ok]+(sv[ok]/sq[ok])[:,None]*y[ok]))
    return pts[np.argmin(np.sum((pts-v)**2,axis=1))]


def constrain(x,S):
    v=x.copy()
    for j,setj in enumerate(S):
        t=slice(25+j*3,28+j*3)
        v[t]=closest(v[t],setj)
    return v
def constraints(S,omit=()):
    cols=np.setdiff1d(np.r_[qc.geoid,25+np.flatnonzero(np.repeat([len(g)>1 for g in S],3))],omit)
    A=[];b=[]
    for j,ids in enumerate(S):
        if len(ids)<2:continue
        U,t=support(ids)[:2];m=np.zeros((len(U),43))
        m[:,25+3*j:28+3*j]=-U
        A.append(m);b.append(t)
    return cols,np.vstack(A)if A else np.empty((0,43)),np.hstack(b)if b else np.empty(0)
def violation(x,S=product):
    g=qc.inverse(x[25:].reshape(6,3))
    vals=[(U@t-s).max()for t,(U,s) in zip(g,(hull3(z)for z in S))]
    return np.array(vals)
@lru_cache(16)
def rays(level,preset='f4c',slot=11):
    cfg=qc.read('models/'+preset+'.json')
    if slot!=11:cfg['slot']=slot
    if level<15:return CPU(cfg,level)
    nodes=grid(16,64,True)if level==16 else grid(8,22,True)
    return CPU(cfg,level,np.vstack((np.zeros((1,3)),nodes,[[0.,1.,0.],[0.,-1.,0.]])))

def qp(H,g,C,s,eta,check=False):
    # Soft optical inequalities, hard catalogue planes after row 40.
    F=cho_factor(H,check_finite=False)
    y=-cho_solve(F,g,check_finite=False)
    t=s+C@y
    shift=eta**-2
    v=t.copy();N=np.empty(0,dtype=int);mu=np.empty(0)
    d=y
    for k in range(20):
        v[N]=np.inf
        bad=np.flatnonzero(v<-2.e-10)
        if not len(bad):break
        if len(bad)>10:bad=bad[np.argpartition(v[bad],9)[:10]]
        N=np.r_[N[mu>1.e-10],bad]
        if len(N)>84:N=N[-84:]
        R=C[N];P=cho_solve(F,R.T,check_finite=False)
        M=R@P
        M.flat[::len(M)+1]+=(N<40)*shift
        U=1./np.maximum(1.e-10,np.sqrt(np.maximum(M.diagonal(),0.)))

        scaled=(M*U)*U[:,None]
        try:mu=U*dual(np.ascontiguousarray(scaled),U*t[N],2.e-12)
        except np.linalg.LinAlgError:mu=U*dual(np.ascontiguousarray(scaled),U*t[N],2.e-9)
        d=y+P@mu
        v=s+C@d
    if not check:return d
    m=np.zeros(len(s));m[N]=mu
    v=s+C@d;v[:40]+=shift*m[:40]
    info=dict(primal=float(min(v)),dual=float(min(m)),stationarity=float(np.linalg.norm(H@d+g-C.T@m,np.inf)),
        comp=float(max(abs(m*v))),active=np.flatnonzero(m>1.e-9).tolist(),cycles=k+1)
    return d,m,info
def merit(r,s,w):
    f=np.minimum(s,0.)
    return r@r+w*w*(f@f)
def refine(x,S,route,reg=.0003,preset='f4c',slot=11,omit=(),provider=None,track=False,prox=None):
    c,A,b=constraints(S,omit)
    U=A[:,c]
    scale=qc.metric[c].copy()
    v=constrain(raw(x),S)
    rows=[];calls=[0,0]
    for level,weight,count in route:
        f=rays(level,preset,slot) if provider is None else provider(level)
        update=True;lm=reg;stagnant=0;accept=0
        for it in range(count):
            if update:
                r=f(optical(v),44,5);calls[0]+=1
                if r is None:return
                y,s=r
                J=pullback(y,v)[c]
                C=np.vstack((pullback(s,v)[c].T,U))
                gaps=np.r_[s[0],b+A@v]
                H=J@J.T;g=J@y[0]
                cost=merit(y[0],s[0],weight)
                if prox is not None:
                    p=prox[1];a=v[25:]-prox[0]
                    cost+=p*(a@a)
                    k=c>=25;H[k,k]+=p;g[k]+=p*a[c[k]-25]
                if not np.isfinite(cost)or cost>1.e9:return
            d=qp(H+np.diag(lm*scale**2),g,C,gaps,weight)
            z=v.copy();z[c]+=d
            if len(U) and min(b+A@z)<-4.e-13:z=constrain(z,S)
            check=f(optical(z),1,5);calls[1]+=1
            next_cost=1.e100 if check is None else merit(check[0][0],check[1][0],weight)

            if prox is not None:next_cost+=prox[1]*np.sum((z[25:]-prox[0])**2)
            update=next_cost<cost
            if update:
                if len(b):assert min(b+A@z)>-3.e-10
                stagnant=stagnant+1 if cost-next_cost<max(1.e-14,1.e-11*cost)else 0
                v=z;lm=max(1.e-10,.33*lm);accept+=1
                if stagnant>=3:break
            else:
                lm*=6.
                if lm>2.e8:break
        o=optical(v)
        r=f(o,1,5);calls[1]+=1
        if r is None:return None
        y,s=r
        value=np.sqrt(merit(y[0],s[0],weight))
        row=[level,it+1,accept,float(value),norm(y[0]),float(s[0].min()),float(max(violation(o,S))),*calls]
        rows.append(row)
        if track:print('stage',row,flush=True)
    return o,value,rows
def probe():
    x,I,cfg=qc.baseline('f4c')
    v=raw(x);S=scopes(I)
    print('consistency',norm(optical(v)-x),violation(x))
    F=rays(16)
    Y,W=F(optical(v),44,5)
    value=norm(Y[0]);dY=pullback(Y,v);dW=pullback(W,v)
    print('dense',value,float(min(W[0])),float(max(violation(x))))
    assert abs(value-.16863459045)<1.e-7
    rng=np.random.default_rng(21917)
    for a in [0,1,2,3]:
        t=rng.normal(size=43)
        if a<2:t[:25]=0.
        t/=norm(t);step=1.e-5
        def calc(d):return [z[0].copy()for z in F(optical(v+d*t),1,5)]
        e=[norm((p-m)/(2*step)-t@r)/norm(t@r)for p,m,r in zip(calc(step),calc(-step),(dY,dW))]
        print('Jac',e);assert max(e)<2.e-6
    for k in [2,3,6,25,300,1501]:
        for _ in range(4):
            ids=tuple(rng.choice(catalogue,k,replace=False).tolist())
            p=rng.normal(size=3)*3.+[12.,1.,0.]
            z=closest(p,ids);A,b=support(ids)[:2]
            e=(A@z-b).max();e1=((V[list(ids)]-z)@(p-z)).max()
            assert max(e,e1)<1.e-9,(k,e,e1)
    print('projection tests passed')


def comparison(tag,source='q4hu62'):
    p=np.load('models/'+source+'.npz')
    x=p['x'];I=np.load('models/hullroot.npz')['I'][int(source[4:])]
    if source=='q4hu62':
        assert desc(I)[:2]==['MISC:Vogt-5ppm']*2
    f=rays(16,'fixed2')
    def assess(x):
        a=f(x,1,5)
        return dict(RMS=norm(a[0][0]),M=float(a[0][0]@a[0][0]/625),optical_slack=float(min(a[1][0])),
           violations=violation(x).tolist(),indices=qc.inverse(x[25:].reshape(6,3)).tolist())
    out={'input':assess(x)};X=[x]
    print('baseline',out['input']['RMS'],out['input']['violations'],flush=True)
    for mode in ['geometry','full','ordinary']:
        S=scopes(I,(0,1),mode=='ordinary')
        if mode=='geometry':
            # Keep the original optical constants. Do not impose any hull.
            y=x.copy()
            for k,w in [(13,35.),(14,400.),(16,3600.)]:
                y,_=tune(y,rays(k,'fixed2'),w,47,.000015,it=5)
            rows=[]
        else:
            y,_,rows=refine(x,S,[(7,7.,68),(13,52.,45),(14,260.,28),(16,3600.,19)],
                            .00003,'fixed2',track=True)
            assert max(violation(y,S))<1.e-10
        X.append(y)
        out[mode]=assess(y);out[mode]['phases']=rows
        print('reoptimized',mode,out[mode]['RMS'],out[mode]['optical_slack'],max(out[mode]['violations']),flush=True)
        save('runs/'+tag+'.json',out)
        np.savez('models/'+tag+'.npz',x=X,I=I,source=source)
if __name__=='__main__':
    if sys.argv[1]=='test':probe()
    if sys.argv[1]=='compare':comparison(*sys.argv[2:])

