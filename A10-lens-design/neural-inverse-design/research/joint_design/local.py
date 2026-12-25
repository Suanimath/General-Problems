"""J03. Physical ray residuals, power coordinates and a continuous subproblem."""
from engine import *
from scipy.optimize import least_squares
from functools import lru_cache

def simple(q):
    return np.r_[np.clip(q[:8],-500.,500.),np.clip(q[8:],TLO,THI)]
def transport(x,index,clip=False):
    """Preserve every paraxial refraction and reduced translation at lambda_d."""
    c,d,n=parameters(x)
    m=np.ones(11);m[MEDIA]=index
    slope=np.diff(np.r_[1.,n]);new=np.diff(np.r_[1.,m])
    require(min(abs(new[CURVED]))>0.,'zero contrast')
    u=np.r_[100.*c[CURVED]*slope[CURVED]/new[CURVED],d*m/n,index]
    if clip:
        u[:8]=np.sign(u[:8])*np.maximum(abs(u[:8]),.2)
        u[8:19]=np.clip(u[8:19],TLO,THI)
    return u
def abcd(x):
    c,d,n=parameters(x)
    K=np.diff(np.r_[1.,n])*c
    z=np.eye(2);stores=[]
    for a,b in zip(K,d/n):
        z=np.array([[1.,0.],[-a,1.]])@z
        stores.append(z)
        z=np.array([[1.,b],[0.,1.]])@z
        stores.append(z)
    return np.array(stores)
def initialize(nd,spec=BASE_SPEC,mode='box'):
    """Use the public starting sign pattern. Solve paraxially for the first and
    last powers so that A equals image distance / focal and C equals -1/f."""
    x=pack(simple(ORIGIN),nd)
    if mode=='center':x[8:19]=.5*(TLO+THI)
    if mode=='flat':return x
    if mode=='init':x[8:19]=TLO+.24*(THI-TLO)
    f=spec[0]
    def coeff(x):return abcd(x)[-3]
    a=coeff(x)[0,0];y=x.copy();y[0]+=1.
    x[0]+=(x[18]/f-a)/(coeff(y)[0,0]-a)
    a,p=coeff(x)[:,0]
    x[7]=100.*(p+1./f)/(a*(1.-x[24]))
    return x

@lru_cache(maxsize=6)
def steering(spec=BASE_SPEC,rim=9):
    base=Rule(spec)
    t=np.pi*np.arange(rim)/(rim-1)
    support=np.column_stack((np.sin(t),np.cos(t)))
    return base,np.vstack((base.bundle,rows(angles(spec)[3:],support),rows([0.],np.array([[1.,0.]]))))
EYE=np.eye(25)
LABEL=np.array([0,0,1,1,1,2,3,3,3,4,4])
IDX=np.r_[0,1,2,-1,3,-1,4,-1,5,6,7]
def gaps(x,info,buff=.0,jac=True):
    c,d,n=parameters(x)
    f=info[106:].reshape(11,-1)
    eye=EYE if f.shape[1]==26 else np.eye(f.shape[1]-1)
    r=f[:,0]
    # A common ease radius for each physical cell. The stop is a plane of zero sag.
    owner=[int(I[np.argmax(r[I])]) for I in GROUPS]
    h=np.array(owner)[LABEL]
    a,b=h[:-1],h[1:]
    loc=np.where(r[a]<r[b],a,b)
    loc[4]=h[4];loc[5]=h[6]
    radius=(1.+buff)*r[loc]
    require(max(abs(c)*(1.+buff)*r[h])<1.,'unsupported cap')
    def sag(k,ir):
        root=np.sqrt(1.-(k*radius)**2)
        val=k*radius**2/(1.+root)
        if not jac:return val,None
        u=k*radius/root
        z=(val**2+radius**2)/(2.*root)
        mat=u[:,None]*f[loc,1:]*(1.+buff)
        mat+=(.01*z*(ir>=0))[:,None]*eye[ir]
        return val,mat
    y,D=sag(c[:-1],IDX[:-1]);v,F=sag(c[1:],IDX[1:])
    g=d[:-1]+np.minimum(0.,v-y)
    J=eye[8:18]+(v<y)[:,None]*(F-D) if jac else None
    return g,J,r[h]*(1.+buff)
GROUPS=[np.flatnonzero(LABEL==i) for i in range(5)]

@lru_cache(maxsize=16)
def basis(spec=BASE_SPEC):
    return steering(tuple(spec))

def evaluate(x,spec=BASE_SPEC,jac=True,physical=True,margin=.25,buff=.01,w=1.):
    rule,allr=basis(tuple(spec))
    y,info=trace(x,allr if physical else rule.bundle,spec[1],jac)
    A=rule.residual(y[:len(rule.bundle)])
    R=A[:,0];J=A[:,1:] if jac else None
    meta=dict(**rule.channels(R),efl=info[0],epl=info[26],bfl=info[52],min_forward=info[104],min_cos=info[105])
    if physical:
        g,K,h=gaps(x,info,buff,jac)
        meta.update(gaps=g,radii=h)
        R=np.r_[R,w*np.minimum(0.,g-margin)]
        if jac:J=np.vstack((J,w*(g<margin)[:,None]*K))
    return R,J,meta
def limits(sign,variable=False,index_bounds=(1.43,1.92)):
    cap=np.array([4.25,4.8,4.8,8.,8.,5.4,5.4,5.4])
    lo=np.r_[np.where(sign>0,.2,-cap),TLO]
    hi=np.r_[np.where(sign>0,cap,-.2),THI]
    if variable:
        lo=np.r_[lo,np.full(6,index_bounds[0])]
        hi=np.r_[hi,np.full(6,index_bounds[1])]
    return lo,hi
class Counter:
    def __init__(self):
        self.value=0;self.jac=0;self.invalid=0
    def report(self):return dict(value=self.value,jac=self.jac,invalid=self.invalid)

def solve(x0,spec=BASE_SPEC,variable=False,physical=True,maxcall=80,margin=.25,buff=.01,w=1.,
          x_scale='jac',index_bounds=(1.43,1.92),guard=None):
    x0=np.asarray(x0)
    starttime=perf_counter()
    lo,hi=limits(np.sign(x0[:8]),variable,index_bounds)
    z0=np.clip(x0[:len(lo)],lo,hi)
    count=Counter()
    rows=basis(tuple(spec))[0].residuals+(10 if physical else 0)
    def p(z):return z if variable else np.r_[z,x0[19:]]
    def eval0(z,grad):
        if grad:count.jac+=1
        else:count.value+=1
        if guard is not None and (count.value+count.jac)%32==0:guard.tick(0,1)
        r,j,b=evaluate(p(z),spec,grad,physical,margin,buff,w)
        return r,j,b
    def fun(z):
        try:return eval0(z,False)[0]
        except ArithmeticError:
            count.invalid+=1
            return np.full(rows,1.e5)
    def jac(z):return eval0(z,True)[1][:,:len(z)]
    try:
        sol=least_squares(fun,z0,jac=jac,bounds=(lo,hi),x_scale=x_scale,
                    max_nfev=maxcall,ftol=3.e-13,xtol=1.e-13,gtol=1.e-12,method='trf')
        x=p(sol.x)
        r,_,m=evaluate(x,spec,False,physical,margin,buff,w)
        count.value+=1
        require(inside(unpack(x),1.e-9),'final bounds')
        return dict(x=x,q=unpack(x),merit=r@r,**m,cost=count.report(),optimality=sol.optimality,
                    seconds=perf_counter()-starttime,status=int(sol.status))
    except (ArithmeticError,ValueError,np.linalg.LinAlgError) as err:
        return dict(issue=str(err),cost=count.report(),seconds=perf_counter()-starttime)
def development():
    root=DATA/'J03';guard=Guard(root)
    nd=indices(START_G)[1]
    results=[]
    for i,mode in enumerate(['box','center','init','flat']):
        x=initialize(nd,mode=mode)
        for var in [False,True]:
            z=solve(x,maxcall=125,variable=var,guard=guard)
            print(mode,var,z.get('J'),z.get('rms_um'),z.get('issue'),z['cost'],round(z['seconds'],2),flush=True)
            if 'x' in z:print('u',np.round(z['x'],4),min(z['gaps']),z['efl'],flush=True)
            results.append(dict(mode=mode,var=var,x0=x,**z))
            save(root/'seeds.json',results)
            guard.tick(2*i+1+int(var),8)
if __name__=='__main__':development()
