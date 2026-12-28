"""Split the glass catalogue in a conditional optical metric.

For each remaining layer, relax other spectra and geometry. The diagonal
block of the inverse damped Gauss-Newton matrix supplies a 3D local metric
after all those degrees of freedom have been eliminated. A plane through
the relaxed solution which separates two long chords of the catalogue
shrinks the hull after branching. Neither sorting nor beam pruning is a
certified bound.
"""
from p4_hull import *

def directions():
    a=(np.arange(40)+.45)/40;t=2*np.pi*np.arange(40)*.618033988749895
    b=np.sqrt(1.-a*a)
    return np.vstack((np.eye(3),np.column_stack((b*np.cos(t),b*np.sin(t),a))))
axes=directions()

def split(x,S,option=0):
    u,v=rays(7)(x,44,4)
    cols,M,b=space(S)
    J=u[1:][cols]
    H=J@J.T+np.diag(3.e-5*metric[cols]**2)
    G=v[1:][cols].T[v[0]<2.e-4]
    H+=6.*G.T@G
    if option>=1:
        active=M[(M@x+b)<.0004][:,cols]
        H+=.005*(active.T@active)
    inv=np.linalg.inv(H)
    vals=[];picks=[];curr=x[25:].reshape(6,3)
    for j,glass in enumerate(S):
        if len(glass)==1:
            picks.append(glass[0]);continue
        k=int(np.flatnonzero(cols==25+3*j)[0])
        R=np.linalg.inv(inv[k:k+3,k:k+3]);R=(R+R.T)*.5
        L=np.linalg.cholesky(R)
        C=h[list(glass)]-curr[j]
        W=C@L
        dist=np.sum(W*W,axis=1)
        closest=dist.argmin()
        picks.append(glass[closest])
        # Closest catalogue point to either side of each plane in the
        # whitened norm. Include the three coordinate normals and PCA axes.
        P=np.vstack((axes,np.linalg.inv(L).T,np.linalg.eigh(W.T@W)[1].T))
        P/=np.linalg.norm(P,axis=1)[:,None]+1.e-20
        dots=W@P.T
        pos=(dots>=0.).sum(0)
        a=np.maximum(0.,np.where(dots>=0.,dots,np.inf).min(0))
        b=np.maximum(0.,-np.where(dots<0.,dots,-np.inf).max(0))
        s=np.minimum(pos,len(glass)-pos)
        good=s>0
        gap=np.zeros_like(a)
        gap[good]=(np.minimum(a[good],b[good])+.25*np.maximum(a[good],b[good]))*(s[good]/len(glass))**.11
        best=gap.argmax()
        mask=dots[:,best]>=0
        if not good[best] or min(dist)<1.e-10 or len(glass)<4:
            mask=np.arange(len(glass))==closest
        # A material point right at a vertex often merits an early trial.
        strength=.70*np.sqrt(min(dist))+.30*gap[best]
        if option==2:strength=np.sqrt(min(dist))+.03*np.std(C,axis=0).max()
        vals.append((strength,float(min(dist)),j,mask))
    if not vals:return None
    _,_,j,mask=max(vals,key=lambda v:v[0])
    left=tuple(np.asarray(S[j])[mask].tolist());right=tuple(np.asarray(S[j])[~mask].tolist())
    assert len(left)*len(right) and len(left)+len(right)==len(S[j])
    return [S[:j]+(z,)+S[j+1:]for z in (left,right)],picks,sum(q[1]for q in vals)

def refine_anchor(source,mode='short'):
    x,I=init(source)
    S=prior(I)
    data=optimize(x,S,route('test'))
    assert data is not None
    return data[0],S

def actual(x,I,order,log):
    i=tuple(int(q)for q in I)
    if i in log:return
    s=tuple((q,)for q in i)
    t=optimize(x,s,[(4,1.,31),(7,10.,28)])
    if t is None:return
    y,c,_=t
    if c<.19:
        t=optimize(y,s,[(13,28.,33),(13,160.,23)])
        if t is None:return
        y,c,_=t
    log[i]=(float(c),y,order)


def save(tag,log,history,source):
    if not log:return
    ix=sorted(log,key=lambda v:log[v][0])[:160]
    c,x,order=zip(*(log[key]for key in ix))
    np.savez('models/'+tag,x=x,I=ix,order=order,c=c,history=history,source=source)

def beam(source,tag,n=14,depth=20,option=0,weight=.09):
    start=time.monotonic()
    x,S=refine_anchor(source)
    leaves=[(x,S,split(x,S,option))]
    log={};history=[]
    for k in range(depth):
        nodes=[]
        for x,S,cuts in leaves:
            if cuts is None:
                actual(x,[s[0]for s in S],k,log);continue
            choices,exact,ss=cuts
            actual(x,exact,k,log)
            for group in choices:
                t=optimize(x,group,[(7,4.,19),(7,22.,15)])
                if t is None:continue
                y,relax,info=t
                if relax>.28:continue
                child=split(y,group,option)
                spent=0. if child is None else child[2]
                if child is None:actual(y,[v[0]for v in group],k+1,log)
                else:nodes.append((relax**2+weight*spent,relax,y,group,child))
        nodes.sort(key=lambda q:q[0])
        if log:
            best=min(log,key=lambda i:log[i][0])
            lb=min((q[1]for q in nodes),default=1.)
            history.append((k,len(nodes),len(log),lb,log[best][0],time.monotonic()-start))
            print('beam',source,*np.round(history[-1],9),desc(best)if k==0 or history[-2][4]>history[-1][4] else '',flush=True)
            if k%4==0:save(tag,log,history,source)
        if not nodes:break
        leaves=[a[2:]for a in nodes[:n]]
    save(tag,log,history,source)
    if log:print('final',source,desc(best),log[best][0],flush=True)

if __name__=='__main__':
    beam(int(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:6]),*map(float,sys.argv[6:7]))

