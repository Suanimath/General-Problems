"""Alternative rear geometry seeds, holding the incident rays through S3 fixed.
The surrogate just generates seeds. Abbe, power, colour, image, mechanical
constraints and every shortlisted score are computed by ordinary tracing.
"""
from d5_last import *
from d5_sweep import probe,gpu,cp,pace
import os
@lru_cache(None)
def module():
    return cp.RawKernel(gpu.source()+Path('d5_sphere.cu').read_text(),'centre5',options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
def infer(X,I,S,n=2,m=4):
    L=cp.asarray(np.ascontiguousarray(G[I],float))
    x=cp.asarray(np.ascontiguousarray(X,float));s=cp.asarray(S,cp.int32)
    p=cp.asarray(nodes(n,m));B=len(x)
    y=cp.full((B,16),np.nan);status=cp.empty(B,cp.int32)
    pace(cp)
    module()(((B+63)//64,),(64,),(x,L,s,p,np.int32(len(p)),np.int32(B),y,status))
    return y.get(),status.get()

def bound(u,j):
    # Check a dense ray set by plugging the inferred roots into the exact
    # necessary condition |J(O)|^2 <= R(T)^2. Use only off-axis fields here.
    R=u['R'];O=u['O']
    X=u['H'][1:]+O.coef[0]*u['t'][1:]
    Y=u['t'][1:]*O.coef[1]
    A=pr.vdot(Y,Y)-R.coef[1]**2
    B=pr.vdot(X,Y)-R.coef[0]*R.coef[1]
    C=pr.vdot(X,X)-R.coef[0]**2+u['J'][1:]**2
    i=A>0
    if not i.any():return 2.,1.e50
    d=np.sqrt((B*B-A*C)[i])
    return max(2.,np.max((-B[i]-d)/A[i])),min(1.e50,np.min((-B[i]+d)/A[i]))
def test(tag='d5_sphere'):
    keys=['d4plane10','d4plane0','d5_twins_fold','d5_twins_same_six','d5_bestLift','d5_bestA','d4exp2','d4sag']
    z,i,s=map(np.array,zip(*(load(k)for k in keys)))
    rows=[]
    for n,m in [(2,4),(5,10),(16,32)]:
        h,ok=infer(z,i,s,n,m)
        assert ok.all()
        for k,x,a,b,v in zip(keys,z,i,s,h):
            u=family(x,G[a],b,n,m*2)
            T=x[5]*10.;q=linear(u)[0];t=linear(u,T)[0]
            err=np.max(abs(v[4:6]-[q,t]))
            assert err<1.e-7,(k,q,t,v)
            lo,hi=bound(u,k)
            # GPU includes zero-weight boundary rays in addition.
            assert v[6]>=lo-1.e-7 and v[7]<=hi+1.e-7 and v[6]<=T<=v[7]
            if n==16:print(k,round(T,2),np.round(v[[4,5,6,7,8,13,14,15]],4))
            rows.append(dict(key=k,n=n,m=m,T=T,inference=v.tolist(),err=float(err),interior=[lo,hi]))
    Path('runs/'+tag+'.json').write_text(json.dumps(rows,indent=1)+'\n')
def seed(x,h):
    T=x[:,5]*10.
    lo=h[:,6];hi=h[:,7]
    t=h[:,[4,5,13,14,15]]
    # Positive in both directions. Include a weaker extrapolation for distant estimates.
    t=np.clip(t,np.maximum(lo,.14*T)[:,None],np.minimum(hi,4.5*T+15)[:,None])
    return np.column_stack([T,t,T+.4*(t[:,0]-T),T+.4*(t[:,1]-T),.5*(t[:,1]+t[:,2])])
def score(X,I,S,n=2,m=4):
    return probe(cp.asarray(X),cp.asarray(I,cp.int32),cp.asarray(S,cp.int32),n,m,.55)
def propose(src='d5_allA',dst='d5_sphA',cap='320'):
    t0=time.monotonic()
    u=np.load('models/'+src+'.npz')
    k0=np.flatnonzero(~np.isin(u['s'],[3,11]))
    z,i,s=[u[b][k0]for b in ('z','I','s')]
    h,ok=infer(z,i,s)
    row=np.flatnonzero((ok==1)&(h[:,6]<=h[:,7])&np.isfinite(h).all(1))
    z,i,s,h,k0=[b[row] for b in (z,i,s,h,k0)]
    T=seed(z,h);N,K=T.shape
    j=np.repeat(np.arange(N),K)
    X=z[j].copy();X[:,5]=T.ravel()/10
    p=score(X,i[j],s[j])
    if type(p) is tuple:p=p[0]
    if hasattr(p,'get'):p=p.get()
    costs=p.reshape(N,K,-1)[:,:,0];costs=np.where(np.isfinite(costs),costs,1.e20)
    ix=np.argmin(costs,axis=1);r=np.arange(N)
    best=costs[r,ix]
    sign=(V[i[:,0]]>V[i[:,1]])
    report=dict(source=src,rows=N,launches=N*K,proposals=K,grid=[2,4],precision='FP64',device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
        source_best=float(costs[:,0].min()),best=float(best.min()),wins=np.bincount(ix,minlength=K).tolist(),
        improved_10pct=int((best<.9*costs[:,0]).sum()),wall=time.monotonic()-t0)
    # Hold the sample fixed between control and selected start.
    order=np.argsort(best)
    take=[]
    for k in np.unique(s+20*sign):
        extra=order[(s+20*sign)[order]==k]
        opt=extra[ix[extra]!=0]
        take.extend(opt[:int(cap)])
    take=np.array(take)
    idx=np.tile(take,2);mode=np.repeat([0,1],len(take))
    choice=mode*ix[idx]
    Z=z[idx].copy();Z[:,5]=T[idx,choice]/10
    np.savez('models/'+dst+'.npz',z=Z,I=i[idx],s=s[idx],R=costs[idx,choice,None],group=mode,proposals=choice,src_idx=k0[idx])
    np.savez_compressed('runs/'+dst+'_screen.npz',T=T,s=s,I=i,h=h,src_idx=k0,scores=costs)
    report['pairs']=len(take)
    print(report)
    Path('runs/'+dst+'.json').write_text(json.dumps(report,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
