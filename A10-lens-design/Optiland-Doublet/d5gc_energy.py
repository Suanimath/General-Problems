"""A G-C objective measured from the actual reference rays, with one
detector eliminated. The proposal uses the cubic monochromatic response
and the exact two spectral transfer rows. No individual refocus.
"""
from d5gc_profile import *
from d5gc_target import images,columns,gram,decomposition,FIELDS
import d5gc_seeds as gen

def entries(X,V,p,f):
    B=columns(X,V,p,f)
    # (constant, S, Q, E, Petzval, Z_F, Z_C, U_F, U_C, common d)
    ans=np.zeros((10,*X.shape));ans[0]=X;ans[5:]=B[1:]
    q=p[None,None];angle=np.sin(np.deg2rad(FIELDS))
    s=np.zeros((3,1,2,1));s[:,0,1,0]=angle
    t=np.sum(q*q,axis=2,keepdims=True);w=np.sum(q*s,axis=2,keepdims=True);a=s*s
    y=np.sum(a,axis=2,keepdims=True)*q
    ans[1]=-q*t/(2.*f**2)
    ans[2]=-(s*t+2.*q*w)/(2.*f)
    ans[3]=-.5*y-s*w
    ans[4]=-.5*y
    return ans
@lru_cache(None)
def material(key,n=8,m=24):
    X,V,p,w,_,f=images(key,n,m)
    q=entries(X,V,p,f)
    return gram(q,V,w)
def schur(G,C,penalty=1.,regularizer=0.):
    M=G+penalty*C
    u=M[-1,:-1]/M[-1,-1]
    T=np.vstack([np.eye(len(u)),-u])
    A=T.T@G@T;B=T.T@C@T
    Q=A+penalty*B
    if regularizer:
        Q[1:,1:]*=1.+regularizer
    return (Q+Q.T)*.5,A,B,T
def coefficients(t,K,L,x0,y0,P):
    U,V=laurent(K,*L[:,:,1].T)
    M=np.zeros((len(L),9,6));D=monomial(1,1)
    M[:,0]=D
    for j in range(5):
        M[:,1:4]+=U[:,:,j,None]*(x0**(j-3))[:,None,None]*monomial(4-j,1)
        M[:,1:4]+=V[:,:,j,None]*(y0**(j-3))[:,None,None]*monomial(1,4-j)
    goal,_=prep_goal(t,0.)
    M[:,1:4]-=goal[None,:,None]*D
    M[:,4]=(np.broadcast_to(P,(len(L),))-sum(t['P']))[:,None]*D
    B=linear_waves(K,L,x0,y0,t['Z'])-t['rows'][None,:,:,None]*D
    M[:,5:7]=B[:,[0,2],0]
    M[:,7:9]=B[:,[0,2],1]
    return M
def gramfactor(Q):
    # Normalize unbalanced mm and inverse EFL coefficients before factoring.
    s=np.sqrt(np.diag(Q))
    j=Q/s[:,None]/s
    lam,U=np.linalg.eigh(j)
    assert lam[0]>-1.e-10
    return np.sqrt(np.maximum(0.,lam))[:,None]*U.T*s
def scored(y,Q):
    return np.sum(y*(y@Q),1)
def energy_curve(t,L,method='dline',penalty=1.,ratio=1.,force=True,first=False,regularizer=0.):
    f=min(t['f'],100.99999);K=dline(t,L,method)
    P=t['P'].sum()*ratio
    x,y,ok=params(P,K,L)
    lo,hi=bounds(K,L,x,y,f,positive_first=first)
    idx=np.flatnonzero(ok&(hi>lo))
    x=x[idx];y=y[idx];a=L[idx];kk=tuple(k[idx]for k in K)
    lo=lo[idx];hi=hi[idx]
    W=coefficients(t,kk,a,x,y,P)
    G,C=material(t['key'])
    Q,A,B,T=schur(G,C,penalty,regularizer)
    R=gramfactor(Q)@W
    D,N=station(R)
    j,r=rootlist(D,lo,hi)
    candidates=[np.arange(len(x)),np.arange(len(x)),j,np.arange(len(x))]
    values=[lo,hi,r,np.clip(x/t['X'],lo,hi)]
    if force:
        for pm in spectral_focus(kk,a,x,y,f):
            b,s=rootlist(pm,lo,hi);candidates.append(b);values.append(s)
    order=np.concatenate(candidates);u=np.concatenate(values)
    kind=np.repeat(np.arange(len(values)),[len(q)for q in values])
    J=tuple(q[order]for q in kk)
    X=x[order]/u;Y=y[order]/(1.-u)
    Z,fc,v,c4=physical(J,X,Y,a[order],f)
    valid=np.isfinite(fc)&np.all(np.isfinite(Z),1)&(X>0.)&(Y>0.)
    if force:valid&=abs(fc)<.099991
    V=evaluate(W[order],u);w=scored(V,Q)
    valid&=np.isfinite(w)
    t0=np.flatnonzero(valid)
    t1=t0[np.argsort(w[t0],kind='stable')]
    k=t1[np.unique(order[t1],return_index=True)[1]]
    return idx[order[k]],kind[k],X[k],Y[k],tuple(z[k]for z in J)
def verify(tag='d5gc_energy'):
    rng=np.random.default_rng(81736);cases=[]
    for key in KEYS:
        X,V,p,w,_,f=images(key,16,64)
        R=entries(X,V,p,f)
        G,C=gram(R,V,w)
        Q,A,B,T=schur(G,C)
        gramerr=np.max(abs(material(key)[0]-G)/(1.+abs(G)))
        trial=0.;axis=0.
        for j in range(28):
            step=np.r_[1.,rng.normal(size=8)*[.1,.02,.01,.01,.00003,.00003,.00003,.00003]]
            d=T@step
            im=np.einsum('j,jfkan->fkan',d,R)
            e=decomposition(im,V,w)
            trial=max(trial,abs(e['G']-step@A@step),abs(e['C']-step@B@step))
            axis=max(axis,abs(d@(G+C)[:,-1]))
        assert trial<1.e-8 and axis<1.e-7
        t=target_rec(key)
        K=tuple(np.array([i])for i in t['frame'])
        L=t['L'][None];p0=sum(t['P'])
        r,s,ok=params(p0,K,L)
        assert ok[0]
        tau=r/t['X']
        M=coefficients(t,K,L,r,s,p0);y=evaluate(M,tau)
        assert abs(y[0,0]-1.)<1.e-9 and np.max(abs(y[0,1:]))<1.e-8
        sol=[]
        for weight in (.25,1.,4.):
            k,kind,x,v,a=energy_curve(t,L,penalty=weight,first=True)
            if not len(k):continue
            u=r/x
            q,A,B,H=schur(G,C,weight)
            cols=evaluate(M,u)
            v0=scored(cols,A)[0];v1=scored(cols,B)[0]
            z,fc,h,c4=physical(a,x,v,L,f)
            rr,g,info=trace(z[0],t['i'],10,16,32)
            sol.append(dict(weight=weight,X=x[0],Y=v[0],kind=int(kind[0]),G=v0,C=v1,estimate=(v0+v1)/1200.,
                             real=float(rr@rr),fc=fc[0],slack=min(g)))
        case=dict(key=key,gram_error=gramerr,energy_error=float(trial),focus_residue=axis,
            inverse=float(abs(y[0,1:]).max()),solves=sol)
        print(key,gramerr,trial,[(v['estimate'],v['real'])for v in sol],flush=True)
        cases.append(case)
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(seed=81736,cases=cases),indent=2)+'\n')
def scan(tag='d5gc_energyA',keys='d5_bestApex,r3fit90103,r3fit90172',count='3200',seed='74398',
         include='mixed',cap='64',slot='tangent',series='-'):
    baseline=gen.methods
    arms={
      'e1':('dline',1.,1.,True,0.),'e4':('dline',4.,1.,True,0.),
      'eLow':('dline',.25,1.,True,0.),'eReg':('dline',1.,1.,True,.2),
      'ePower':('GCpower',1.,1.,True,0.),'eRaised':('dline',1.,1.02,True,0.),
      'eCut':('dline',1.,.98,True,0.),'eOpen':('dline',1.,1.,False,0.)}
    def group(t,L,key):
        if key not in arms:return baseline(t,L,key)
        method,beta,ratio,active,reg=arms[key]
        return energy_curve(t,L,method,beta,ratio,active,slot=='tangent',reg)
    try:
        gen.methods=group
        gen.run(tag,keys,'static,dline,FC,GC,'+','.join(arms)if series=='-'else series,count,seed,cap,include,slot)
    finally:gen.methods=baseline
    f=Path('runs/'+tag+'.json')
    u=json.loads(f.read_bytes())
    u.update(profile_digest=hashlib.sha256(Path('d5gc_profile.py').read_bytes()).hexdigest(),
             energy_digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    f.write_text(json.dumps(u,indent=2)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
