"""DG02. Enforce focal length algebraically, before tracing any real ray.

This is a local solver, not a claim that all sign configurations have a
nonsingular last-surface pivot. Every accepted design is checked on the
original objective, with its own choice of sensor solve.
"""
from kernel import *
from boxls import sqp
from cylinder import hinges

EMPTY=np.zeros((0,5))
def first(z):return trace(z,EMPTY,0,False)[1][:78]
EYE=np.eye(37)
PV=9
def focus(z,target,defocus=0.,jac=False,pivot=PV):
    """Solve C=-1/f using one free curvature, then A+image*C=0 plus defocus."""
    x=z.copy()
    a=first(x)
    if pivot==PV:
        power=-1./a[0]
        height=a[52]/a[0]
        require(abs(height)>1.e-7 and abs(x[24]-1.)>.1,'pivot singular')
        x[PV]+=100.*(power+1./target)/(height*(1.-x[24]))
        x[18]=height*target+defocus
        if not jac:return x,None
        b=first(x)
    else:
        # The C-entry of the ray matrix is affine in any one surface power.
        coeff=-a[1+pivot]/(a[0]*a[0])
        require(abs(coeff)>1.e-10 and np.isfinite(coeff),'pivot singular')
        x[pivot]+=(1./target-1./a[0])/coeff
        b=first(x)
        x[18]=b[52]+defocus
        if not jac:return x,None
    F=b[1:26];L=b[53:78]
    require(abs(b[0]-target)<5.e-9 and abs(F[pivot])>1.e-9,'focal solve')
    A=EYE.copy()
    A[pivot,:25]=-F/F[pivot];A[pivot,pivot]=0.
    A[18,:25]=L@A[:25,:25]
    A[18,18]=1.
    return x,A

# Adjacent spherical surfaces of the same physical element must admit the
# same clear radius. The stop is an infinite plane for the clearance check.
GROUPS=[np.array(v) for v in ([0,1],[2,3,4],[5],[6,7,8],[9,10])]
OWNER=np.array([0,0,1,1,1,2,3,3,3,4,4])
CI=np.r_[0,1,2,3,4,-1,5,6,7,8,9]
DI=np.r_[10,11,12,13,-1,-1,14,15,16,17,18]
def common_clearance(z,cover,grad,buff):
    n=11;Q=cover[:,0]
    radii=np.array([int(a[np.argmax(Q[a])]) for a in GROUPS])[OWNER]
    a,b=radii[:-1],radii[1:]
    ix=np.where(Q[a]<Q[b],a,b)
    ix[4]=radii[4];ix[5]=radii[6]
    p=Q[ix]*(1.+buff)
    c=np.zeros(n);c[CURVED]=z[:10]*.01
    support=Q[radii]*(1.+buff)
    require(np.max(abs(c)*support)<1.,'surface does not cover aperture')
    def sag(cur,idx):
        q=np.sqrt(1.-(cur*p)**2);v=cur*p*p/(1.+q)
        if not grad:return v,None
        J=(cur*p/q*(1.+buff))[:,None]*cover[ix,1:]
        J+=(.005*(p*p+v*v)/q*(idx>=0))[:,None]*EYE[idx]
        return v,J
    va,Da=sag(c[:-1],CI[:-1]);vb,Db=sag(c[1:],CI[1:])
    d=thickness(z)
    g=d[:-1]+np.minimum(vb-va,0.)
    A=None
    if grad:
        A=EYE[DI[:-1]]*(DI[:-1]>=0)[:,None]+(va>vb)[:,None]*(Db-Da)
    return g,A,support

def clearance(z,cover,grad,buff):
    """Conform to each face's needed clear aperture plus a guard.
    Beyond each face's clear cap, test a planar shoulder at the rim sag.
    The minimum thickness occurs on axis, at the smaller rim or at the
    larger rim. Independently report the stricter common cylinder check.
    """
    r=cover[:,0]*(1.+buff)
    c=np.zeros(11);c[CURVED]=z[:10]*.01
    require(max(abs(c)*r)<1.,'missing face aperture')
    shape=np.arange(11)
    def sag(surf,owner):
        h=r[owner];k=c[surf];ix=CI[surf]
        q=np.sqrt(1.-(k*h)**2);v=k*h*h/(1.+q)
        if not grad:return v,None
        J=(k*h/q*(1.+buff))[:,None]*cover[owner,1:]
        J+=(.005*(h*h+v*v)/q*(ix>=0))[:,None]*EYE[ix]
        return v,J
    a=shape[:-1];b=shape[1:]
    mn=np.where(r[a]<r[b],a,b)
    left,A=sag(a,mn);right,B=sag(b,mn)
    rim,C=sag(shape,shape)
    options=np.stack([np.zeros(10),right-left,np.diff(rim)])
    d=thickness(z)
    which=np.argmin(options,axis=0)
    gaps=d[:-1]+options[which,a]
    J=None
    if grad:
        D=np.stack([np.zeros_like(A),B-A,np.diff(C,axis=0)])
        J=EYE[DI[:-1]]*(DI[:-1]>=0)[:,None]+D[which,a]
    return gaps,J,r

def metric(z,e,gradient=True,margin=.32,buff=.006,beta=.0,pivot_sign=-1.,probe=None,pivot=PV,cylinder=False):
    Y,clear,info=e.real(z,gradient,probe)
    main,v=e.channels(Y)
    poly,p=e.polychromatic(Y)
    g,G,heights=clearance(z,clear,gradient,buff)
    # Full-physics checks later use a denser rim. Minimum cap separation
    # is conservative for equal heights. Optical samples check forward steps.
    h=np.r_[g-margin,z[18]-3.1,pivot_sign*z[pivot]-.100001]
    if cylinder:
        extra,X=hinges(z,clear,gradient,buff,margin)
        h=np.r_[h,extra]
    if gradient:
        A=np.vstack((G,EYE[18],pivot_sign*EYE[pivot]))
        if cylinder:A=np.vstack((A,X))
        H=np.column_stack((np.minimum(h,0.),(h<0.)[:,None]*A))
    else:H=np.minimum(h,0.)[:,None]
    parts=[main]
    if beta>0:parts.append(poly*np.sqrt(beta))
    parts.append(H)
    r=np.vstack(parts);res=r[:,0]
    info.pop('dF');info.pop('dB')
    return res,r[:,1:] if gradient else None,dict(**info,**v,**p,heights=heights,gaps=g,
                  merit=res@res,color=poly[:,0]@poly[:,0],smallest=float(min(g)))

def straight(z,ids,f=CODE_F,free=False,k=0,full=False,rim=17,buff=.006):
    """Evaluate actual physical prescription, with no focal correction.
    F is an independent estimate valid only after checking that penalties
    other than focal error are zero. The upstream vector is authoritative."""
    e=rule(k,full,rim)
    x=z.copy()
    if not free:x[18]=parax(z)[1]
    r,J,m=metric(x,e,False,buff=buff,pivot_sign=np.sign(x[PV]))
    q=unpack(x,free)
    return dict(f=f,free=free,ids=np.array(ids),q=q,z=x,F=m['pure']+(m['efl']-f)**2,
             inside=inside(q,1.e-8),packet=e.packet,**m)

class Parameterization:
    def __init__(self,z0,f=CODE_F,free=False,dmax=2.,model=None,pivot=PV):
        self.pivot=pivot
        self.f=f;self.free=free
        self.model=model
        self.z0=z0.copy()
        self.sign=np.where(z0[:10]>=0.,1.,-1.)
        self.var=np.r_[np.delete(np.arange(10),pivot),np.arange(10,19 if free else 18)]
        cap=np.array([5.55,5.8,6.8,7.8,8.,8.,7.8,6.8,5.8,5.55])
        lo=np.r_[np.where(self.sign>0.,.1,-cap),np.full(8,.251),-dmax]
        hi=np.r_[np.where(self.sign>0.,cap,-.1),[20.,50.,20.,20.,20.,20.,50.,20.],dmax]
        unit=np.r_[np.full(10,.27),np.full(8,1.6),.14]
        z=z0.copy()
        z[18]=z0[18]-parax(z0)[1] if free else 0.
        self.lo=lo[self.var];self.hi=hi[self.var]
        self.units=unit[self.var];self.x0=np.clip(z[self.var],self.lo,self.hi)
        if model is not None:
            x,l,u,scale=model.variables(z0)
            self.lo=np.r_[self.lo,l];self.hi=np.r_[self.hi,u];self.x0=np.r_[self.x0,np.clip(x,l,u)]
            self.units=np.r_[self.units,scale]
    def decode(self,x,gradient):
        n=len(self.var)
        z=self.z0.copy();z[self.var]=x[:n]
        if self.model is not None:z[19:],B=self.model.decode(x[n:],gradient)
        z,M=focus(z,self.f,z[18] if self.free else 0.,gradient,self.pivot)
        if not gradient:return z,None
        D=M[:,self.var]
        if self.model is not None:D=np.c_[D,M[:,19:]@B]
        return z,D

class Probe:
    def __init__(self,e):
        self.e=e;self.bun=np.ascontiguousarray(e.bun[e.small])
        self.values=[None]*3;self.cost=0
    def capture(self,k,y):
        self.values[k]=y[self.e.small].reshape(-1,y.shape[2])
    def prepare(self,B,units):
        w=np.vstack(self.values)
        self.ys=w[:,0];self.A=(w[:,1:]@B)*units[None,:]
    def correct(self,z,step,lo,hi,mu):
        active=(step>lo+1.e-7)&(step<hi-1.e-7)
        if not active.any():return step
        y=[]
        for k in range(3):
            self.cost+=len(self.bun)
            y.append(trace(z,self.bun,k,False,self.e.epd)[0].ravel())
        v=np.concatenate(y)-self.ys-self.A@step
        A=self.A[:,active]
        G=A.T@A;G.flat[::len(G)+1]+=mu*mu
        adjust=-np.linalg.solve(G,A.T@v)
        t=step.copy();t[active]+=adjust
        return np.clip(t,lo,hi)

def solve(z0,f=CODE_F,free=False,k=5,maxcall=90,beta=.0,correction=True,margin=.32,buff=.006,
          guard=None,mu=.008,model=None,history=False,rim=9,jac_limit=None,pivot=PV,cylinder=False,evaluator=None,
          deadline=None):
    """Bounds apply to actual lens geometry. Damped Gauss-Newton with actual
    acceptance; a measured small pencil error may correct the trial step."""
    t=perf_counter();cpu=process_time()
    e=rule(k,False,rim) if evaluator is None else evaluator
    P=Parameterization(np.asarray(z0),f,free,model=model,pivot=pivot)
    probe=Probe(e)
    count=0;nj=0;invalid=0;accepted=0;logs=[]
    def cost():
        return dict(value=count,jac=nj,packet=e.packet,forward_rays=e.packet*count+probe.cost,
           derivative_rays=e.packet*nj,extra=probe.cost,invalid=invalid,accepted=accepted,
           seconds=perf_counter()-t,cpu=process_time()-cpu)
    def tick():
        if guard is not None and (count+nj)%12==0:guard.tick(0,1)
    def work(q,grad):
        return metric(q,e,grad,margin,buff,beta,P.sign[pivot],probe if grad and correction else None,pivot,cylinder)
    x=P.x0.copy();units=P.units
    try:
        z,_=P.decode(x,False)
        count+=1
        r,_,meta=work(z,False)
        status=0
        while count<maxcall and (jac_limit is None or nj<jac_limit):
            if deadline is not None and process_time()>=deadline:status=2;break
            tick()
            z,M=P.decode(x,True)
            nj+=1
            r,J,meta=work(z,True)
            A=(J@M)*units[None,:]
            if correction:probe.prepare(M,units)
            H=A.T@A;g=A.T@r
            val=r@r
            lo=(P.lo-x)/units;hi=(P.hi-x)/units
            ok=False
            while count<maxcall:
                if deadline is not None and process_time()>=deadline:status=2;break
                tick()
                D=H.copy();D.flat[::len(g)+1]+=mu*mu
                step=sqp(D,g,lo,hi)
                v=r+A@step;pred=val-v@v
                if pred<max(1.e-17,1.e-12*val) or mu>1.e4:
                    status=1;break
                count+=1
                ratio=-1.;new=None
                try:
                    tx=np.clip(x+units*step,P.lo,P.hi)
                    tz,_=P.decode(tx,False)
                    if correction:
                        corrected=probe.correct(tz,step,lo,hi,max(mu*2.,.002))
                        tx=np.clip(x+units*corrected,P.lo,P.hi)
                        tz,_=P.decode(tx,False)
                    tr,_,u=work(tz,False)
                    new=tr@tr;ratio=(val-new)/pred;ok=(ratio>.002)
                except ArithmeticError:
                    invalid+=1
                if history:logs.append([count,val,new,mu,ratio,pred,float(np.linalg.norm(step))])
                if ok:
                    accepted+=1
                    x=tx;z=tz;meta=u;r=tr
                    if ratio>.84:mu=max(5.e-7,.5*mu)
                    elif ratio<.2:mu*=2.
                    break
                mu*=3.
            if not ok:break
        q=unpack(z,free)
        return dict(z=z,q=q,**meta,history=logs,cost=cost(),status=status,inside=inside(q,1.e-8))
    except (ArithmeticError,ValueError,np.linalg.LinAlgError) as ex:
        return dict(issue=str(ex),cost=cost(),history=logs)
def brief(tag,v):
    if 'issue' in v:print(tag,v['issue'],flush=True);return
    print(tag,'%.9g'%v['pure'],'poly',np.round(v['poly_um'],3),'D',np.round(v['rms_um'][0],3),
          'gap',round(v['smallest'],4),'step',round(v['min_forward'],4),v['inside'],
          round(v.get('cost',{}).get('cpu',0.),3),flush=True)
def templ(sign=(1,-1),free=False):
    z,g=initial(free)
    z[[3,6]]=.1*np.asarray(sign)
    return z,g
def run():
    root=DATA/'DG02';guard=Guard(root)
    for i,(free,j,h) in enumerate(product((False,True),(1,-1),(-1,1))):
        dest=root/f'trial_{i}.json'
        if dest.exists():continue
        z,g=templ((j,h),free)
        v=solve(z,free=free,guard=guard,history=True)
        brief((i,free,j,h),v)
        info=dict(start=z,ids=g,free=free,sign=[j,h],fit=v)
        if 'z' in v:
            d=straight(v['z'],g,free=free)
            info['full_grid']=d
            print('  full','%.10g'%d['F'],'step',d['min_forward'],flush=True)
        save(dest,info)
        guard.tick(i+1,8)
if __name__=='__main__':run()

