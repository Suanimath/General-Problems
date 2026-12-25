"""Material hull continuation and exact geometric polishing on actual glasses."""
from spectral import *
from scipy.spatial import ConvexHull
from time import process_time

class Model:
    def __init__(self):
        b=table()
        self.names=np.array(list(b.keys()),object)
        f,n,c=indices(self.names,b)
        D=f-c
        self.index=np.array([n,f,c]).T
        self.n=n;self.D=D;self.vd=(n-1)/D
        self.chart=np.column_stack((n,D))
        self.points=np.column_stack((n,self.vd))
        self.bounds=(n.min(),n.max())
        v=ConvexHull(self.chart).vertices
        v=np.roll(v,-np.argmin(n[v]))
        j=np.argmax(n[v])
        self.lo=self.chart[v[:j+1]]
        self.hi=self.chart[np.r_[v[0],v[:j-1:-1]]]
        self.fit=np.linalg.lstsq(np.c_[np.ones(len(n)),n-1.,D],(n-c)/D,rcond=None)[0]
        self.lookup={g:i for i,g in enumerate(self.names)}
        require(np.all(np.diff(self.lo[:,0])>0) and np.all(np.diff(self.hi[:,0])>0),'convex hull')
    def id(self,g):return np.array([self.lookup[u] for u in g])
    def ends(self,n):
        def side(t):
            i=np.clip(np.searchsorted(t[:,0],n,'right')-1,0,len(t)-2)
            m=(t[i+1,1]-t[i,1])/(t[i+1,0]-t[i,0])
            return t[i,1]+(n-t[i,0])*m,m
        a,b=side(self.lo);c,d=side(self.hi)
        return a,b,c,d
    def encode(self,z):
        a,b,c,d=self.ends(z[19:25])
        y=z[25:31]-z[31:37]
        return np.r_[z[:25],np.where(c-a>1.e-9,np.clip((y-a)/np.maximum(c-a,1.e-9),0.,1.),.5)]
    def decode(self,x,jac=True):
        n=x[19:25];u=x[25:]
        a,b,c,d=self.ends(n)
        D=a+(c-a)*u
        p=self.fit
        pp=p[0]+(n-1.)*p[1]+D*p[2]
        y=np.r_[x[:25],n+(1.-pp)*D,n-pp*D]
        if not jac:return y,None
        B=np.zeros((37,31));B[:25,:25]=np.eye(25)
        Dn=b+(d-b)*u
        Du=c-a
        h=pp+D*p[2]
        i=np.arange(6)
        B[i+25,i+19]=1.-p[1]*D+(1-h)*Dn
        B[i+31,i+19]=1.-p[1]*D-h*Dn
        B[i+25,i+25]=(1.-h)*Du
        B[i+31,i+25]=-h*Du
        return y,B
    def nearest(self,z,mode='normal'):
        d=z[19:25];df=z[25:31]-z[31:37]
        if mode=='glass':
            vd=(d-1.)/df
            a=(self.n[None,:]-d[:,None])/.6
            b=(self.vd[None,:]-vd[:,None])/80
        else:
            a=self.n[None,:]-d[:,None]
            b=(self.D[None,:]-df[:,None])*12.
        return list(self.names[np.argmin(a*a+b*b,axis=1)])

@lru_cache(1)
def model():return Model()
def initial(mode='center',spec=BASE_SPEC,g=None):
    g=START_G if g is None else g
    return spectrum(initialize(indices(g,table())[1],spec,mode),g)

def polychromatic(z0,spec=BASE_SPEC,variable=False,maxcall=150,beta=1.,margin=.35,buff=.01,
          w=1.,guard=None,settings=(3,8,9,True),x_scale='jac',method='trf',monitor=None,
          model_fn=None):
    """Spherical local solver. Relaxation uses a proposal-only manifold."""
    start=perf_counter();cpu=process_time()
    count=Counter()
    m=model() if model_fn is None else model_fn
    e=color_rule(tuple(spec),*settings)
    lo,hi=limits(np.sign(z0[:8]),variable,m.bounds)
    if variable:lo=np.r_[lo,np.zeros(6)];hi=np.r_[hi,np.ones(6)]
    x0=np.clip(m.encode(z0) if variable else z0[:19],lo,hi)
    def decode(x,grad):return m.decode(x,grad) if variable else (np.r_[x,z0[19:]],None)
    def cost():
        return dict(**count.report(),rays=e.cost,value_rays=count.value*e.cost,
                    jac_rays=count.jac*e.cost,seconds=perf_counter()-start,cpu=process_time()-cpu)
    def evaluate_x(x,jac=False):
        if jac:count.jac+=1
        else:count.value+=1
        if guard is not None and (count.value+count.jac)%24==0:guard.tick(0,1)
        z,B=decode(x,jac)
        r,J,u=e.evaluate(z,jac,beta,margin,buff,w)
        if jac:
            J=J@B if B is not None else J[:,:19]
        return r,J,u,z
    def fun(x):
        try:
            r,J,u,z=evaluate_x(x)
            if monitor is not None:monitor(count,z,u)
            return r
        except ArithmeticError:
            count.invalid+=1
            return np.full(e.size,1.e5)
    def jac(x):return evaluate_x(x,True)[1]
    try:
        fit=least_squares(fun,x0,jac=jac,bounds=(lo,hi),x_scale=x_scale,method=method,
               ftol=3.e-13,xtol=1.e-13,gtol=1.e-12,max_nfev=maxcall)
        r,J,u,z=evaluate_x(fit.x)
        require(inside(unpack(z),1.e-9),'bounds')
        return dict(z=z,q=unpack(z),**u,optimality=fit.optimality,cost=cost(),status=fit.status)
    except (ArithmeticError,ValueError,np.linalg.LinAlgError) as err:
        return dict(issue=str(err),cost=cost())

def brief(tag,z):
    print(tag,z.get('issue','ok'),*[round(z.get(key,-1.),7) for key in ('merit','J','color_J','efl')],
       'rms',np.round(z.get('rms_um',[]),3),'poly',np.round(z.get('poly_um',[]),3),
       round(z['cost']['cpu'],3),flush=True)

def development():
    root=DATA/'J07';guard=Guard(root)
    cases=[('center',1.),('init',1.),('box',1.),('flat',1.),('center',4.),('init',4.),('box',4.)]
    for i,(mode,beta) in enumerate(cases):
        f=root/f'trial_{i}.json'
        if f.exists():continue
        z=initial(mode)
        s=polychromatic(z,variable=True,maxcall=220,guard=guard,beta=beta)
        brief(str(i)+' relax',s)
        result=dict(mode=mode,beta=beta,init=z,relax=s)
        if 'z' in s:
            v=s['z']; g=model().nearest(v)
            print(g,np.round(v[:8],4),flush=True)
            z0=spectrum(v,g);z0[:19]=transport(v[:25],z0[19:25],True)[:19]
            p=polychromatic(z0,maxcall=180,beta=beta,guard=guard)
            brief('near',p)
            result.update(glasses=g,rounded=p)
        save(f,result);guard.tick(i+1,len(cases))
if __name__=='__main__':development()

