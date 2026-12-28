"""Positive ranking of entire catalogues with an implicit image polynomial.
Reconstruct ray residuals on complex contours only at the reference system.
The score model is the squared norm of a polynomial, never an unconstrained
Taylor expansion of a nonnegative merit function.
"""
from r3_implicit import *
from hashlib import sha256
from project import allpairs
from gpu import cp,optimize,grids,merit
from r3_exchange import EPS,schedule,budget


def rays(A,model,t):
    x=predict(model,t)
    u=t*model['units']+model['u0']
    out=[]
    for m in range(0,len(u),40000//A.nr):
        s=slice(m,m+40000//A.nr)
        g=material(cp.asarray(u[s]),cp)
        z,_=move(cp.asarray(x[s]),g,model['anchor'],cp)
        pace(cp)
        out.append(A.evaluate(z,g,FIXED_F,grad='residual').get())
    return np.concatenate(out)


def contour(A,model,D,radius,m,base):
    assert m%2==0
    phase=np.exp(2j*np.pi*np.arange(m//2+1)/m)
    t=(D[:,None,:]*(radius*phase[None,:,None])).reshape(-1,6)
    raw=rays(A,model,t).reshape(len(D),len(phase),-1)
    out=[]
    for k in range(1,int(model['degree'])+1):
        factor=phase**(-k)*(2./m/radius**k)
        factor[[0,-1]]*=.5
        out.append(np.einsum('j,nja->na',factor,raw-base).real)
    return out


def fit(tag,model):
    info=json.loads(Path('runs/'+tag+'_response.json').read_text())
    A=Adjoint(cp,info['grid'])
    t0=time.monotonic()
    r=rays(A,model,np.zeros((1,6)))
    assert abs(np.sum(r**2)-model['y0'][0])<1.e-9
    ndim=int(model['degree'])
    rng=np.random.default_rng(82354)
    def unit(k):
        a=rng.normal(size=(k,6))
        return a/np.linalg.norm(a,axis=1,keepdims=True)
    a=unit(2*len(multi(ndim))+16);b=unit(18)
    training=contour(A,model,a,.22,16,r)
    checks=contour(A,model,b,.167,20,r)
    C=[r]
    rows=[]
    for k,(v,w)in enumerate(zip(training,checks),1):
        M=monomial(a,k)
        c,_,rank,S=np.linalg.lstsq(M,v,rcond=None)
        assert rank==M.shape[1]
        test=np.max(np.linalg.norm(monomial(b,k)@c-w,axis=1))
        train=np.max(np.linalg.norm(M@c-v,axis=1))
        rows.append(dict(k=k,training=float(train),holdout=float(test),coefficients=rank,
                         condition=float(S.max()/S.min())))
        assert max(test,train)<2.e-4
        C.append(c)
    Z=np.concatenate(C,axis=0)
    # An orthogonal change of basis in detector residual space. No truncation.
    R=np.linalg.qr(Z.T,mode='r').T
    print('projection residuals',rows)
    assert np.max(abs(R@R.T-Z@Z.T))<1.e-7
    params=dict(terms=rows,seconds=time.monotonic()-t0,fit_rays=A.rays,adjoint_rays=info['preparation_rays'],
                fit_directions=len(a),holdout_directions=len(b),grid=info['grid'],adjoint_seconds=info['elapsed'])
    return R,Z,params


kernel=cp.RawKernel(r'''
extern "C" __global__ void basis(const double*coords,const int*pair,const int*parents,
             const int*slot,int n,int count,double*x){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=n)return;
    double a[6];
    for(int k=0;k<6;k++)a[k]=coords[3*pair[2*j+(k>=3)]+k%3];
    x[j]=1.;
    for(int h=1;h<count;h++)x[h*n+j]=x[parents[h]*n+j]*a[slot[h]];
}
''','basis')


class Ranker:
    def __init__(self,model,R):
        self.model=model;self.degree=int(model['degree'])
        self.coeff=cp.asarray(R)
        self.u0=model['u0'];self.units=model['units']
        self.g=cp.asarray(G)
        s=coordinates(np.repeat(G[:,None,:],2,axis=1))[:,:3]
        self.D=cp.asarray((s-self.u0[:3])/self.units[:3])
        # Separate tables for slot-specific normalization. Precompute the
        # second table in the same column layout as the first.
        assert np.array_equal(self.units[:3],self.units[3:])
        self.D=cp.concatenate((self.D,cp.asarray((s-self.u0[3:])/self.units[3:])),axis=0)
        self.keys=[()]+[tuple(v)for k in range(1,self.degree+1)for v in multi(k)]
        inv={x:i for i,x in enumerate(self.keys)}
        self.parent=cp.asarray([inv[x[:-1]]for x in self.keys],dtype=cp.int32)
        self.slot=cp.asarray([0]+[x[-1]for x in self.keys[1:]],dtype=cp.int32)
        self.X=cp.asarray(np.vstack([model['x'+str(j)] for j in range(self.degree+1)]))
        assert len(self.keys)==len(self.X)==len(self.coeff)
    def matrix(self,p):
        n=len(p)
        pair=cp.asarray(p,dtype=cp.int32,order='C').copy()
        pair[:,1]+=len(G)
        X=cp.empty((len(self.keys),n))
        kernel(((n+127)//128,),(128,),(self.D,pair,self.parent,self.slot,np.int32(n),np.int32(len(self.keys)),X))
        return X.T
    def design(self,p,arm=1):
        M=self.matrix(p)
        x=M@self.X
        z,d=move(x,self.g[cp.asarray(p)],self.model['anchor'],cp)
        a=cp.zeros((len(z),9));a[:,:7]=z;a[:,7]=.5;a[:,8]=FIXED_F-100.
        return a
    def score(self,p):
        rows=[]
        for j in range(0,len(p),49152):
            pace(cp)
            M=self.matrix(p[j:j+49152])
            y=M@self.coeff
            v=cp.sqrt(cp.sum(y*y,axis=1))
            rows.append(v.get())
        return np.concatenate(rows)
    def validate(self,P,V,Z):
        p=np.r_[np.arange(0,len(P),max(1,len(P)//127)),np.argsort(V)[:64]]
        D=(coordinates(G[P[p]])-self.u0)/self.units
        M=np.column_stack([np.ones(len(D))]+[monomial(D,k)for k in range(1,self.degree+1)])
        val=np.linalg.norm(M@Z,axis=1)
        err=float(np.max(abs(val-V[p])/(1.+val)))
        dx=move(predict(self.model,D),G[P[p]],self.model['anchor'],np)[0]
        delta=float(np.max(abs(dx-self.design(P[p]).get()[:,:7])/(1.+abs(dx))))
        print('CPU-GPU',err,delta)
        assert max(err,delta)<1.e-8
        return dict(error=err,shape=delta,N=len(p))


def score(tag,out,keep=8192):
    t0=time.monotonic()
    model=loadmap(tag);key=str(model['key'])
    R,Z,meta=fit(tag,model)
    a=Ranker(model,R)
    P=allpairs()
    if V[model['ref'][0]]>V[model['ref'][1]]:P=P[:,::-1]
    P=P.astype(np.int32,order='C')
    t1=time.monotonic()
    val=a.score(P)
    assert np.all(np.isfinite(val))
    toc=time.monotonic()
    ix=np.argsort(val,kind='stable')
    top=ix[:keep];pairs=P[top];z=a.design(pairs)
    v=a.validate(P,val,Z)
    g=a.g[cp.asarray(pairs)];s=cp.full(len(top),10,dtype=cp.int32)
    pace(cp)
    trial=cp.sqrt(merit(grids(z,g,s,8,EPS)[:,0],.09)).get()*1.e3
    print('best ranks',[(j+1,[names[t]for t in pairs[j]],val[top[j]],trial[j])for j in range(5)])
    ref=load('r3focus')[1]
    j=np.flatnonzero(np.all(P[ix]==ref,axis=1))
    baseline=np.flatnonzero(np.all(P[ix]==model['ref'],axis=1))
    device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    doc=dict(key=key,model=tag,sha256=sha256(P.tobytes()).hexdigest(),pairs=len(P),keep=len(pairs),
        reference_rank=int(j[0])+1 if len(j)else None,seed_rank=int(baseline[0])+1,nominal_F=FIXED_F,
        training=meta,validation=v,screen_seconds=toc-t1,elapsed=time.monotonic()-t0,device=device,
        polynomial_rank_first=[[names[t]for t in r]for r in pairs[:20]],under_2um=int(np.sum(trial<2.)),
        real_screen_rays=len(pairs)*9*len(grid(8)[0]))
    doc['total_forward_labels']=doc['training']['fit_rays']+doc['training']['adjoint_rays']+doc['real_screen_rays']
    print('ranks',doc['reference_rank'],doc['seed_rank'],'forward',doc['total_forward_labels'],'proxy<2',doc['under_2um'])
    np.savez_compressed('runs/'+out+'_scan.npz',pair=P,estimate=val,rank=top,proxy=trial,R=R)
    np.savez_compressed('models/'+out+'_seeds.npz',z=z.get(),i=pairs,s=s.get(),predicted=val[top],c=trial)
    Path('runs/'+out+'.json').write_text(json.dumps(doc,indent=2,default=int)+'\n')


if __name__=='__main__':score(*sys.argv[1:3])
