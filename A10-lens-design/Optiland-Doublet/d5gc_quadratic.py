"""Match two full-system powers and two back-focus contrasts by one quadratic.

The isolated d powers p,q are fixed. In contrast to the Petzval cubic, both
color back foci are specified relative to d and total Petzval is free.
Either shape coordinate is used as the scalar unknown according to the
better conditioned affine relation. The regular formula assumes a nonzero
power determinant and a compatibility equation of rank one.
"""
from pathlib import Path
from fractions import Fraction as F
import numpy as np,json,sys,time
from r2_extended import extend
extend()
from base import G,unique,load,names
from d5gc_principal import poly,product,det,div1,value,take,direct,inverse,digest
from d5gc_chart import key_data,raymap

def goal_from(Z,L):
    S,w,sh,M=direct(Z,L)
    p,q,P,F1,C1,fc=S.T
    H=(p+q-1)/(p*q)
    z0=1-H*p-sh[:,3]
    return poly(p,q,F1,C1,M[0][0]/F1-z0,M[1][0]/C1-z0),w,sh
def system(L,S,free='auto'):
    p,q,f1,c1,df,dc=S.T;n,m=L[:,:,1].T
    h=(p+q-1)/(p*q);ld=(1-p)/q
    def data(k,phi,delta):
        a,b=L[:,:,k].T
        d=(a-n)/(n-1);e=(b-m)/(m-1)
        v=n*(1+d)/a;w=m*(1+e)/b
        const=((1-p*v/phi)/(q*w)-ld-delta)/e
        slope=-p*v*d/(phi*q*w*e)
        return d,e,v,w,phi,const,slope
    f=data(0,f1,df);c=data(2,c1,dc)
    a=f[-1]-c[-1];b=df-dc;z=c[-2]-f[-2]
    # a*x - b*y = z. In the x chart the y slope may even vanish.
    assert free in ('auto','x','y')
    use_x=abs(a)<abs(b) if free=='auto' else np.full(len(p),free=='x')
    scale=np.where(use_x,b,a)
    x=poly(np.where(use_x,0*p,z)/scale,b/scale)
    y=poly(np.where(use_x,-z,0*p)/scale,a/scale)
    def one(line,delta):
        d,e,v,w,phi,k0,k1=line
        psi=(ld+delta)[:,None]*y-k1[:,None]*x
        psi[:,0]-=k0
        U=d[:,None]*x;W=e[:,None]*y;U[:,0]+=1;W[:,0]+=1
        R=h[:,None]*product(U,W)
        R[:,:2]-=U/(q*w)[:,None]+W/(p*v)[:,None]
        R[:,0]+=phi/(p*q*v*w)
        return d[:,None]*W,e[:,None]*U,R,psi,W
    l1,r1,v1,a1,w1=one(f,df);l2,r2,v2,a2,w2=one(c,dc)
    Delta=det(l1,r1,l2,r2)
    A=det(l1,v1,l2,v2)
    B=det(v1,r1,v2,r2)
    errors=[Delta[:,2],A[:,3],B[:,3],*(a1-a2).T]
    Delta=Delta[:,:2];A=A[:,:3];B=B[:,:3]
    t=-m[:,None]*y;t[:,0]+=m-1
    N=product(t,A)
    T=q[:,None]*N-product(product(t,y),Delta)
    T[:,:3]+=q[:,None]*A
    num=product(y,N)-product(a1,T)
    div,rem1=div1(num,w1)
    eq,rem2=div1(div,w2)
    errors.extend([rem1,rem2])
    return dict(poly=eq,det=Delta,B=B,A=A,k1=x,k2=y,focal_den=T,compatibility=scale[:,None],
                use_x=use_x[:,None],linear=poly(a,b,z),
                errors=poly(*errors))
def reconstruct(L,S,f,R,y):
    x=value(R['k1'],y)
    r={key:poly(value(R[key],y))for key in ('A','B','det','k2','focal_den')}
    return inverse(L,S,f,r,x)
def solve(L,S,f,lo=-4.,hi=6.,filter_physical=True,free='auto'):
    from d5_sagcoma import proots
    with np.errstate(all='ignore'):
        R=system(L,S,free)
    valid=np.isfinite(R['poly']).all(1)&(abs(R['compatibility'][:,0])>1.e-11)
    s=np.max(abs(R['poly']),axis=1)
    valid&=s>1.e-30
    ok=np.flatnonzero(valid)
    info=dict(quadratics=len(L),well_posed=len(ok),free_x=int(R['use_x'][ok].sum()),
              roots=0,regular=0,retained=0,distinct=0)
    if not len(ok):return ok,ok,np.empty(0),np.zeros((0,9)),info
    eq=R['poly'][ok]/s[ok,None]
    i,j,y=proots(eq,lo,hi,False)
    ix=ok[i];info['roots']=len(ix)
    r=take(R,ix)
    with np.errstate(all='ignore'):
        Z,c4,sh,h=reconstruct(L[ix],S[ix],f[ix],r,y)
        rankloss=np.flatnonzero(abs(h[:,0])<1.e-10)
        info.update(tried_focal_recovery=len(rankloss))
        if len(rankloss):
            from d5gc_nopole import recover
            j0=rankloss
            sel=ix[j0]
            xx=value(r['k1'][j0],y[j0]);yy=value(r['k2'][j0],y[j0])
            a0,a1,a2,a3=recover(L[sel],S[sel],f[sel],xx,yy)
            use=(np.min(abs(a3),axis=1)>1.e-16)&np.isfinite(a0).all(1)
            Z[j0[use]],c4[j0[use]],sh[j0[use]],h[j0[use]]=a0[use],a1[use],a2[use],a3[use]
            info['used_focal_recovery']=int(use.sum())
        T,sig,shift2=goal_from(Z,L[ix])
        err=np.max(abs(T-S[ix])/np.maximum(1.,abs(S[ix])),1)
        residual=np.max(abs(shift2-sh)/(1.+abs(sh)),1)
        good=np.isfinite(Z).all(1)&np.isfinite(c4)&(err<1.e-8)&(residual<1.e-8)
        good&=np.min(abs(h),1)>1.e-16
        info['regular']=int(good.sum())
        if filter_physical:
            good&=np.all(Z[:,[3,5]]>=.2,1)&(Z[:,4]>=0)&(Z[:,0]>=0.)
            good&=np.all(Z[:,3:6]<=90.,axis=1)&(abs(Z[:,0])<15.)
            good&=np.all(abs(Z[:,1:3])<22.,axis=1)&(abs(c4)<22.)
            n,m=L[ix,:,1].T
            A=raymap(*(Z[:,:3].T*f[ix]/100),c4,*(10*Z[:,3:6].T/f[ix]),n,m)[0][0]
            good&=A>.1
    info.update(retained=int(good.sum()),distinct=int(len(np.unique(ix[good]))),
         max_mismatch=float(np.max(err[good],initial=0.)),remainder=float(np.max(abs(R['errors'][ok]),initial=0.)))
    return ix[good],j[good],y[good],Z[good],info
def target(t,projection=None):
    S,sg,sh,M=direct(t['x'][None],t['L'][None])
    R=goal_from(t['x'][None],t['L'][None])[0][0]
    if projection is None:return R
    delta=np.asarray(projection)
    alpha0=t['M'][0]-t['Z']
    for i,(a,b,c,d)in enumerate(M):
        alpha=a[0]+t['Z']*c[0]+delta[i]
        beta=b[0]+t['Z']*d[0]+delta[i+2]
        power=(1-alpha*d[0])/beta
        R[i+2]=power
        R[i+4]=alpha/power-alpha0
    return R
def exact(key):
    fp=Path('models/'+key+'.json');rp=Path('models/'+key+'.report.json')
    z=json.loads(fp.read_bytes(),parse_float=F)
    r=json.loads(rp.read_bytes(),parse_float=F)
    X=np.array([list(map(F,z['z']))],dtype=object)
    L=np.array([[a['refractive_indices_FdC']for a in r['geometry']['elements']]],dtype=object)
    S,w,sh=goal_from(X,L)
    R=system(L,S,'y')
    assert np.all(R['errors']==0)
    assert value(R['poly'],w[:,1])[0]==0
    z,c4,k,h=reconstruct(L,S,X[:,8]+100,R,w[:,1])
    assert np.all(z[:,:6]==X[:,:6])and np.all(k==sh)
    R2=system(L,S,'x')
    assert np.all(R2['errors']==0)and value(R2['poly'],w[:,0])[0]==0
    z2,c42,k2,h2=reconstruct(L,S,X[:,8]+100,R2,w[:,0])
    assert np.all(z2==z)and np.all(c42==c4)and np.all(k2==sh)
    a,b,c=R['poly'][0,::-1]
    assert a!=0
    y2=-b/a-w[0,1]
    alt=dict(sigma2=float(y2))
    if y2!=w[0,1]:
        q,C,K,t=reconstruct(L,S,X[:,8]+100,R,np.array([y2],object))
        D,ww,ss=goal_from(q,L)
        assert np.all(S==D)and np.all(K==ss)
        assert value(R2['poly'],ww[:,0])[0]==0
        q2,C2,K2,t2=reconstruct(L,S,X[:,8]+100,R2,ww[:,0])
        assert np.all(q2==q)and np.all(C2==C)and np.all(K2==K)
        alt.update(sigma1=float(ww[0,0]),z=np.array(q[0],float).tolist(),
             nonnegative_gap=bool(q[0,4]>=0),tangent=bool(q[0,0]>=0),
             center_thickness=bool(min(q[0,3],q[0,5])>=F(1,5)),
             exact_reconstruction=True)
    return dict(key=key,source=digest(fp),official=digest(rp),targets=np.array(S[0],float).tolist(),
            first_sigma=np.array(w[0],float).tolist(),exact_reconstruction=True,dual_chart=True,
            linear=np.array(R['linear'][0],float).tolist(),
            quadratic_normalized=np.array(R['poly'][0]/max(abs(R['poly'][0])),float).tolist(),
            other=alt)
def run(tag='d5gc_quadratic'):
    from d5gc_proposals import pools,candidates
    from d5gc_target import transfer
    rng=np.random.default_rng(197188)
    rows=[]
    for key in ('r3fit90172','r3fit90103','d5_bestApex'):
        t=key_data(key);t['key']=key
        rec=exact(key)
        print('exact',key,rec['other'],flush=True)
        M=1024;L=G[rng.choice(unique,(M,2))]
        Z=t['x'][None]+rng.standard_normal((M,9))*[.06,.2,.16,1.1,.02,.2,0.,0.,0.]
        S,sg,sh=goal_from(Z,L)
        i,j,v,z,info=solve(L,S,Z[:,8]+100.,filter_physical=False)
        err=np.max(abs(z[:,:6]-Z[i,:6])/(1.+abs(Z[i,:6])),1)
        best=np.full(M,np.inf);np.minimum.at(best,i,err)
        rec.update(recovery=[int(sum(best<eps))for eps in (1.e-8,1.e-6,1.e-4)],total=M,own_targets=info)
        P=candidates(t,pools(unique,t['i'],22511,48),22565,'shuffle')
        P=np.vstack([t['i'],P[~np.all(P==t['i'][None],axis=1)]])
        shift=transfer(key,8,24,pen=(1.,))[0][1.]['change']
        go=target(t);ga=target(t,shift)
        assert np.max(abs(target(t,np.zeros(4))-go))<1.e-11
        rec['proposals']=[]
        for kind,goal in [('anchor',go),('actual_response',ga),('flat',np.r_[go[:2],1.,1.,0.,0.])]:
            S=np.broadcast_to(goal,(len(P),6))
            i,j,y,x,record=solve(G[P],S,np.full(len(P),t['f']))
            record.update(goal=goal.tolist(),anchor_branches=int(sum(i==0)),kind=kind)
            if kind=='anchor' and np.any(i==0):
                record['anchor_error']=float(np.min(np.max(abs(x[i==0,:6]-t['x'][None,:6]),1)))
            rec['proposals'].append(record)
        print('round trip',key,rec['recovery'],'accepted',[(a['kind'],a['distinct'])for a in rec['proposals']],flush=True)
        rows.append(rec)
    Path('runs/'+tag+'.json').write_text(json.dumps(rows,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
