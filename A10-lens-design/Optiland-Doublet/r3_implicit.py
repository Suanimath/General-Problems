"""Higher-order implicit response of a spherical doublet to material changes.

We represent the stationary geometry by multivariate homogeneous polynomials
in six spectral coordinates. Cauchy coefficient extraction only takes place
during preparation. No lens with a non-catalog spectrum is exported.
"""
from r3_adjoint import *
import itertools,time,sys

UNITS=np.array([.05,.1,.004,.05,.1,.004])
FIXED_F=100.999997


def multi(j):
    return np.array(list(itertools.combinations_with_replacement(range(6),j)))


def monomial(a,j):
    return np.prod(a[:,multi(j)],axis=2)


def loadmap(tag):
    p=np.load('runs/'+tag+'_response.npz')
    return {k:p[k] for k in p.files}


def predict(model,t,degree=None):
    out=np.broadcast_to(model['x0'],(len(t),7)).astype(np.result_type(t,model['x0']))
    for k in range(1,1+int(model['degree']if degree is None else degree)):
        out+=monomial(t,k)@model['x'+str(k)]
    return out


def vec(z,g):
    x=np.zeros((len(z),9));x[:,:7]=z;x[:,7]=.5;x[:,8]=FIXED_F-100.
    return x


class Profile:
    def __init__(self,key,k,xp,focal_length=FIXED_F):
        z,i,s=load(key);assert s==10
        self.key=key;self.u0=coordinates(G[i]);self.x0=z[:7].copy()
        self.n=G[i,1];self.ref=i;self.efl=focal_length
        self.xp=xp;self.fun=Adjoint(xp,k)
        self.blocks=0
        self.rate=max(1,36000//self.fun.nr)
    def eval(self,x,t):
        xp=self.xp
        u=self.u0+t*UNITS
        def run(x,u):
            if xp is not np:pace(xp)
            g=material(xp.asarray(u),xp)
            z,d=move(xp.asarray(x),g,self.n,xp)
            score,g=self.fun.evaluate(z,g,self.efl)
            self.blocks+=1
            out=xp.concatenate((score[:,None],g*d),axis=1)
            return out.get()if xp is not np else out
        p=[run(x[i:i+self.rate],u[i:i+self.rate])for i in range(0,len(u),self.rate)]
        y=np.concatenate(p)
        if not np.all(np.isfinite(y)):raise ValueError('analytic continuation outside regular domain')
        return y
    def linear(self,x):
        u=np.zeros((14,13),dtype=np.complex128)
        u[1:]=1.e-19j*np.eye(13)
        y=self.eval(x+u[:,:7],u[:,7:])
        D=y[1:,1:].imag.T*1.e19
        H=D[:,:7]
        a=np.linalg.norm(H-H.T)/np.linalg.norm(H)
        assert a<1.e-9
        return y[0].real,.5*(H+H.T),D[:,7:],a
    def initialize(self):
        x=self.x0
        series=[]
        for it in range(8):
            y,H,D,defect=self.linear(x)
            w=np.linalg.eigvalsh(H)
            assert w[0]>0.
            change=np.linalg.solve(H,y[1:])
            print('Newton',it,y[0],max(abs(change)),w[0],defect)
            series.append(dict(energy=float(y[0]),step=float(max(abs(change))),eigenvalues=w.tolist(),defect=float(defect)))
            if max(abs(change))<1.e-9:break
            if max(abs(change))>1.:raise ValueError('center is not an interior branch')
            x=x-change
        assert max(abs(change))<1.e-8
        self.H=H
        self.y=y;self.x0=x
        self.coef=[x,-np.linalg.solve(H,D)]
        self.coef[1]=self.coef[1].T
        return series
    def jet(self,t):
        out=[np.tile(self.x0,(len(t),1))]
        for j,q in enumerate(self.coef[1:],1):out.append(monomial(t,j)@q)
        return out
    def extract(self,t,k,radius,m):
        assert m%2==0
        ph=np.exp(2j*np.pi*np.arange(m//2+1)/m)
        tau=radius*ph
        X=self.jet(t)
        full=sum(r[:,None,:]*tau[None,:,None]**j for j,r in enumerate(X))
        U=t[:,None,:]*tau[None,:,None]
        raw=self.eval(full.reshape(-1,7),U.reshape(-1,6)).reshape(len(t),len(tau),8)
        factor=ph**(-k)*(2./m/radius**k)
        factor[[0,-1]]*=.5
        # Center subtraction improves the constant term leak into high orders.
        a=np.einsum('j,nja->na',factor,raw-self.y).real
        return a[:,0],np.linalg.solve(self.H,-a[:,1:].T).T
    def raise_order(self,k,radius=.22,m=16):
        rng=np.random.default_rng(401831+7*k)
        basis=multi(k)
        D=np.r_[np.eye(6),rng.standard_normal((2*len(basis)+12,6))]
        D/=np.linalg.norm(D,axis=1,keepdims=True)
        Y=monomial(D,k)
        e,X=self.extract(D,k,radius,m)
        p,_,rank,s=np.linalg.lstsq(Y,np.column_stack((e,X)),rcond=None)
        assert rank==len(basis)
        # Fresh directions, smaller contour. No test pair is used for the fit.
        test=rng.standard_normal((12,6));test/=np.linalg.norm(test,axis=1,keepdims=True)
        w,v=self.extract(test,k,radius*.72,m+4)
        out=monomial(test,k)@p
        zerr=max(abs(w-out[:,0]))/(1.+max(abs(w)))
        diff=np.max(abs(v-out[:,1:]))/(1.+np.max(abs(v)))
        rel=np.linalg.norm(Y@p[:,1:]-X)/np.linalg.norm(X)
        print('order',k,'n',len(basis),'fit',rel,'cond',s[0]/s[-1],'cross',diff,zerr)
        record=dict(order=k,radius=radius,fft=m,samples_fit=len(D),holdout=len(test),terms=len(basis),
            cond=s[0]/s[-1],reconstruction=rel,holdout_shape=diff,holdout_merit=zerr)
        if max(zerr,diff,rel)>2.e-4:raise ValueError('coefficient check outside tolerance')
        self.coef.append(p[:,1:].copy())
        return record,p[:,0]


def train(key,tag,degree=3,k=3,radius=.22):
    import cupy as cp
    start=time.monotonic()
    a=Profile(key,k,cp)
    init=a.initialize()
    doc=dict(key=key,degree=degree,grid=k,initial=init,device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    params=dict(u0=a.u0,anchor=a.n,ref=a.ref,units=UNITS,degree=degree,hessian=a.H,
        y0=a.y,x0=a.x0,x1=a.coef[1],efl=FIXED_F,key=key)
    records=[]
    for j in range(2,degree+1):
        r,p=a.raise_order(j,radius)
        params.update({'e'+str(j):p,'x'+str(j):a.coef[-1]})
        records.append(r)
    doc.update(coefficients=records,preparation_rays=a.fun.rays,blocks=a.blocks,elapsed=time.monotonic()-start)
    np.savez_compressed('runs/'+tag+'_response.npz',**params)
    Path('runs/'+tag+'_response.json').write_text(json.dumps(doc,indent=2)+'\n')
    print('prepared',key,a.fun.rays,'sec',doc['elapsed'])


if __name__=='__main__':train(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),*map(float,sys.argv[5:]))
