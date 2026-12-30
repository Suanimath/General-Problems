"""Cubic inversion with two signed spectral principal-plane motions.

Specify the two isolated d powers p,q, total d Petzval, F and C full-system
powers and F-C axial back-focus difference. Lengths use the d EFL as unit.
All algebra up to 'solve' also accepts exact rational object arrays.
The generated coordinates are proposals; only real-ray checks can accept.
"""
from pathlib import Path
from fractions import Fraction as F
import numpy as np,json,sys,hashlib,time
from r2_extended import extend
extend()
from base import G,load,unique,names,V
from d5gc_chart import existing,raymap,key_data
from d5gc_buch import setup

def poly(*args):return np.column_stack(args)
def product(A,B):
    y=np.zeros((len(A),A.shape[1]+B.shape[1]-1),dtype=A.dtype)
    for i in range(A.shape[1]):y[:,i:i+B.shape[1]]+=A[:,i,None]*B
    return y
def det(A,B,C,D):return product(A,D)-product(B,C)
def div1(A,B):
    # Divide a quartic by the known affine factor, ascending powers.
    h=A.copy()
    for j in range(A.shape[1]-1):
        h[:,j]/=B[:,0]
        h[:,j+1]-=B[:,1]*h[:,j]
    return h[:,:-1],h[:,-1]
def value(A,x):
    v=A[:,-1].copy()
    for a in A.T[-2::-1]:v=v*x+a
    return v
def direct(Z,L):
    """Extract the six targets by direct interface operations."""
    f=Z[:,8]+100
    n,m=L[:,:,1].T
    c,d,a=(Z[:,:3]*f[:,None]/100).T
    t,g,w=(Z[:,3:6]*10/f[:,None]).T
    Ah,_,Ch,_=raymap(c,d,a,0,t,g,w,n,m)[0]
    b=(Ch+1)/((1-m)*Ah)
    M,P,F0,R0=raymap(c,d,a,b,t,g,w,n,m)
    p=-F0[2];q=-R0[2];petz=P[0]+P[1]
    s1=1-P[0]/p;s2=1-P[1]/q
    shifts=poly((1-F0[3])/p,(1-F0[0])/p,(1-R0[3])/q,(1-R0[0])/q)
    rows=[raymap(c,d,a,b,t,g,w,L[:,0,k],L[:,1,k])[0]for k in (0,2)]
    Fm,Cm=rows
    v=-Fm[2];r=-Cm[2]
    return poly(p,q,petz,v,r,Fm[0]/v-Cm[0]/r),poly(s1,s2),shifts,rows
def system(L,S):
    p,q,P,phif,phic,focus=S.T
    n,m=L[:,:,1].T
    h=(p+q-1)/(p*q)
    # w1 is the unknown sigma_1=1-Petzval_front/p.
    w1=poly(0*p,0*p+1)
    w2=poly((p+q-P)/q,-p/q)
    def line(k,phi):
        a,b=L[:,:,k].T
        x=(a-n)/(n-1);y=(b-m)/(m-1)
        u=w1*x[:,None];v=w2*y[:,None]
        u[:,0]+=1;v[:,0]+=1
        d=n*(1+x)/a;e=m*(1+y)/b
        # Unknowns are B=sigma_1*b_1 and A=sigma_2*a_2.
        left=x[:,None]*v;right=y[:,None]*u
        t=product(u,v)*h[:,None]
        t[:,:2]-=u/(q*e)[:,None]+v/(p*d)[:,None]
        t[:,0]+=phi/(p*q*d*e)
        # Principal back focal distance numerator L_lambda.
        obs=-u*(p*d/phi)[:,None]
        obs[:,0]+=1;obs/=(q*e)[:,None]
        return left,right,t,obs,v
    C1,D1,R1,L1,V1=line(0,phif)
    C2,D2,R2,L2,V2=line(2,phic)
    Delta=det(C1,D1,C2,D2)
    B=det(R1,D1,R2,D2)
    A=det(C1,R1,C2,R2)
    errors=[Delta[:,2],A[:,3],B[:,3]]
    Delta=Delta[:,:2];B=B[:,:3];A=A[:,:3]
    T=-m[:,None]*w2;T[:,0]+=m-1
    numerator=product(T,A)
    denominator=q[:,None]*numerator-product(product(T,w2),Delta)
    denominator[:,:3]+=q[:,None]*A
    # Signed front principal-motion denominator and true gap numerator.
    t1=-n[:,None]*w1;t1[:,0]+=n-1
    front=p[:,None]*product(t1,B)-product(product(t1,w1),Delta)
    front[:,:3]+=p[:,None]*B
    gap=h[:,None]*product(product(w1,w2),Delta)-product(w2,B)-product(w1,A)
    errors.append(gap[:,3])
    def focal(L,V):
        w=product(L,denominator)
        w[:,:4]-=numerator
        z,rem=div1(w,V);errors.append(rem)
        return z
    xf=focal(L1,V1);xc=focal(L2,V2)
    coeff=xf-xc-focus[:,None]*denominator
    return dict(poly=coeff,det=Delta,A=A,B=B,k2=w2,focal_den=denominator,front=front,
                gap=gap[:,:3],focusF=xf,focusC=xc,errors=poly(*errors))
def inverse(L,S,f,r,x):
    """Convert regular roots to curvatures, physical thicknesses and gap."""
    p,q,P,phif,phic,focus=S.T
    n,m=L[:,:,1].T
    H=(p+q-1)/(p*q)
    y=value(r['k2'],x)
    d=value(r['det'],x)
    b1=value(r['B'],x)/(x*d)
    a2=value(r['A'],x)/(y*d)
    def conjugate(short,w,m,s):
        t=m*(1-s)-1
        long=t*short/(w*(1+t)*short-t)
        tau=w*short*short/(w*(1+t)*short-t)
        return long,tau
    a1,tau1=conjugate(b1,p,n,x)
    b2,tau2=conjugate(a2,q,m,y)
    c1=p*b1/((n-1)*tau1)
    c2=p*a1/((1-n)*tau1)
    c3=q*b2/((m-1)*tau2)
    c4=q*a2/((1-m)*tau2)
    g=H-b1-a2
    z=poly(c1*100/f,c2*100/f,c3*100/f,f*n*tau1/10,f*g/10,f*m*tau2/10,
         0*f,(0*f+1)/2,f-100)
    return z,c4,poly(a1,b1,a2,b2),poly(d,x,y,value(r['focal_den'],x))
def rational(L,S,f,r,x):
    """An independent parameterization using only polynomial evaluations."""
    p,q=S[:,0],S[:,1]
    n,m=L[:,:,1].T
    a,b,y,h,fa,fb,g=[value(r[k],x)for k in ('A','B','k2','det','front','focal_den','gap')]
    t1=n*(1-x)-1;t2=m*(1-y)-1
    r1=fa/b;s1=t1*x*h/b;r2=t2*y*h/a;s2=fb/a
    T1=n*p*b*b/(x*h*fa)
    T2=m*q*a*a/(y*h*fb)
    gap=g/(x*y*h)
    z=poly(100*r1/((n-1)*f),100*s1/((1-n)*f),100*r2/((m-1)*f),
           T1*f/10,gap*f/10,T2*f/10,0*f,(0*f+1)/2,f-100)
    return z,s2/(1-m)
def take(r,i):return {k:v[i]for k,v in r.items()}
def solve(L,S,f,lo=-4.,hi=6.,filter_physical=True):
    from d5_sagcoma import proots
    r=system(L,S)
    scale=np.max(abs(r['poly']),axis=1)
    eq=r['poly']/np.maximum(1.e-100,scale)[:,None]
    idx,j,x=proots(eq,lo,hi,False)
    info=dict(cubics=len(L),roots=len(x),remainder=float(np.max(abs(r['errors']))))
    q=take(r,idx)
    with np.errstate(all='ignore'):
        Z,c4,shifts,regular=inverse(L[idx],S[idx],f[idx],q,x)
        # The original six targets are re-evaluated independently.
        T,w,dp,_=direct(Z,L[idx])
        error=np.max(abs(T-S[idx])/np.maximum(1.,abs(S[idx])),axis=1)
        discrepancy=np.max(abs(dp-shifts)/(1.+abs(shifts)),axis=1)
        valid=(error<1.e-8)&(discrepancy<1.e-8)&np.isfinite(Z).all(1)&np.isfinite(c4)
        valid&=(np.min(abs(regular),axis=1)>1.e-16)
        info.update(regular=int(valid.sum()))
        if filter_physical:
            valid&=np.all(Z[:,[3,5]]>=.2,1)&(Z[:,4]>=0)&(Z[:,0]>=0.)
            valid&=np.all(Z[:,3:6]<=90.,axis=1)&(abs(Z[:,0])<15.)
            valid&=np.all(abs(Z[:,1:3])<22.,axis=1)&(abs(c4)<22.)
            n,m=L[idx,:,1].T
            C=raymap(*(Z[:,:3].T*f[idx]/100),c4,*(10*Z[:,3:6].T/f[idx]),n,m)[0]
            valid&=C[0]>.1
    ids=idx[valid]
    info.update(retained=len(ids),distinct=int(len(np.unique(ids))),max_mismatch=float(np.max(error[valid],initial=0.)))
    return ids,j[valid],x[valid],Z[valid],info

def shifted(L,S,w,K,adjust_power=True,adjust_planes=True):
    """Reconstruct both spectral matrices, or freeze one of the two effects."""
    p,q=S[:,0],S[:,1]
    a,b,c,d=K.T
    g=(p+q-1)/(p*q)-b-c
    t=[]
    for k in (0,2):
        nd=L[:,:,1];N=L[:,:,k]
        D=(N-nd)/(nd-1);u=1+w*D
        scale=nd*(1+D)*u/N if adjust_power else 1+D
        shift=1/u if adjust_planes else 0*u+1
        first=p*scale[:,0];last=q*scale[:,1]
        H=g+b*shift[:,0]+c*shift[:,1]
        top=a*shift[:,0];end=d*shift[:,1]
        phi=first+last-H*first*last
        A=1-H*first-end*phi
        right=1-H*last
        B=H+right*end+A*top
        C=-phi;D=right-top*phi
        t.append((A,B,C,D))
    return t
def exact(key):
    source=Path('models/'+key+'.json')
    official=Path('models/'+key+'.report.json')
    z=json.loads(source.read_bytes(),parse_float=F)
    r=json.loads(official.read_bytes(),parse_float=F)
    X=np.array([list(map(F,z['z']))],dtype=object)
    L=np.array([[a['refractive_indices_FdC']for a in r['geometry']['elements']]],dtype=object)
    S,w,K,M=direct(X,L)
    motion=shifted(L,S,w,K)
    assert np.all(np.array(motion)==np.array(M))
    R=system(L,S);v=w[:,0]
    assert np.all(R['errors']==0) and np.all(value(R['poly'],v)==0)
    assert R['poly'][0,-1]!=0
    Z,c4,k,regs=inverse(L,S,X[:,8]+100,R,v)
    assert np.all(Z[:,:6]==X[:,:6])and np.all(k==K)
    zz,cc4=rational(L,S,X[:,8]+100,R,v)
    assert np.all(zz==Z)and np.all(cc4==c4)
    for name,row in zip(['focusF','focusC'],M):
        assert value(R[name],v)[0]/value(R['focal_den'],v)[0]==-row[0][0]/row[2][0]
    assert all(v!=0 for v in regs[0])
    gap=(S[:,0]+S[:,1]-1)/(S[:,0]*S[:,1])
    assert gap[0]==K[0,1]+K[0,2]+X[0,4]*10/(X[0,8]+100)
    b=R['poly'][0]
    def display(T):return np.asarray(T,float).tolist()
    effect={}
    for p,q in ((False,False),(True,False),(False,True),(True,True)):
        H=shifted(L,S,w,K,p,q)
        matrix=np.asarray(H,float)[:,:,0]
        BFL=(-matrix[:,0]/matrix[:,2])*float(X[0,8]+100)
        effect['power_%d_plane_%d'%(p,q)]=dict(power_FC=(-matrix[:,2]).tolist(),
             focus_difference_mm=float(BFL[0]-BFL[1]))
    return dict(key=key,recipe=digest(source),report=digest(official),targets=display(S[0]),sigma=display(w[0]),
                true_gap_mm=float(X[0,4]*10),equivalent_gap_mm=float(gap[0]*(X[0,8]+100)),
                real_principal_shift_mm=display(K[0]*(X[0,8]+100)),
                normalized_coefficients=display(b/max(abs(b))),formal_degree=3,
                exact_reconstruction=True,regular_values=display(regs[0]),effects=effect)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def target(t,projection=None):
    y,w,k,M=direct(t['x'][None],t['L'][None])
    S=y[0]
    if projection is not None:
        step=np.asarray(projection)
        phi=[];focus=[]
        for j,(a,b,c,d)in enumerate(M):
            alpha=float(a[0]+c[0]*t['Z'])+step[j]
            beta=float(b[0]+d[0]*t['Z'])+step[j+2]
            power=(1.-alpha*d[0])/beta
            phi.append(power)
            focus.append(alpha/power)
        S[3:]=[phi[0],phi[1],focus[0]-focus[1]]
    return S
def test(tag='d5gc_cubic'):
    from d5gc_proposals import pools,candidates
    from d5gc_target import transfer
    rng=np.random.default_rng(41385);records=[]
    for key in ('r3fit90172','r3fit90103','d5_bestApex'):
        t=key_data(key);t['key']=key
        rec=exact(key)
        print('exact',key,rec['sigma'],rec['equivalent_gap_mm'],rec['effects'],flush=True)
        M=1024;L=G[rng.choice(unique,(M,2))]
        Z=t['x'][None]+rng.standard_normal((M,9))*[.06,.2,.16,1.1,.02,.2,0.,0.,0.]
        S,sg,sh,A=direct(Z,L)
        H=shifted(L,S,sg,sh)
        err=float(np.max(abs(np.array(A)-np.array(H))))
        assert err<1.e-9
        f=100.+Z[:,8]
        ix,_,v,x,info=solve(L,S,f,filter_physical=False)
        residual=np.max(abs(x[:,:6]-Z[ix,:6])/(1.+abs(Z[ix,:6])),axis=1)
        recovered=np.full(M,np.inf)
        np.minimum.at(recovered,ix,residual)
        counts=[int(sum(recovered<eps))for eps in (1.e-8,1.e-6,1.e-4)]
        rec.update(own_targets=info,max_shift_error=err,recovery=counts,total=M)
        groups=pools(unique,t['i'],22511,48)
        P=candidates(t,groups,22565,'shuffle')
        P=np.vstack([t['i'],P[~np.all(P==t['i'][None],axis=1)]])
        goals=transfer(key,8,24,pen=(1.,))[0][1.]['change']
        goal0=target(t);goal1=target(t,goals)
        assert np.max(abs(target(t,np.zeros(4))-goal0))<1.e-11
        rec['proposals']=[]
        for alpha in (0.,.25,.65,1.):
            goal=goal0+alpha*(goal1-goal0)
            S=np.broadcast_to(goal,(len(P),6))
            k,j,s,x,summary=solve(G[P],S,np.full(len(P),t['f']))
            record=dict(alpha=alpha,goal=goal.tolist(),anchor_branches=int(sum(k==0)),**summary)
            if alpha==0. and np.any(k==0):
                record['incumbent_error']=float(np.min(np.max(abs(x[k==0,:6]-t['x'][None,:6]),1)))
            rec['proposals'].append(record)
        print('tested',key,'round trips',counts,'sample',rec['proposals'][0],flush=True)
        records.append(rec)
    Path('runs/'+tag+'.json').write_text(json.dumps(records,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':test(*sys.argv[1:])
