"""Constrained profile of expansion and physically advancing a spherical pupil.

The shared sensor is eliminated analytically in each ray evaluation.
Inequality multipliers are reported in unscaled clearance units.
"""
from d4_opt import *
from scipy.linalg import null_space

class Arm:
    def __init__(self,x,i,s,mode,e=1.e-5,n=8,m=14):
        self.x=x.copy();self.i=i;self.s=s;self.mode=mode
        self.ids=np.array([0,1,2,3,4,5,8]+([7] if s==4 else []))
        self.l=np.array([1.,1.,1.,4.,1.,3.,.1,.25,.55])[self.ids]
        self.keep=[k for k in range(25) if k not in (20,21) or (k==21 and s!=10)]
        self.w=np.array([2.e2]*4+[12.,.1,.5,.5,.1,.1,1.,40.,.1,.1,1.,40.,.4,.4,30.,30.,5.,.2,1.,.2,.12])
        self.n=n;self.m=m;self.calls=0;self.e=e
    def real(self,v):
        x=self.x.copy()
        x[self.ids]+=v*self.l
        return x
    def value(self,v):
        self.calls+=1
        x=self.real(v)
        r,g,a=trace(x,self.i,self.s,self.n,self.m,self.e)
        return np.r_[r@r,a[16] if self.mode=='A' else x[0]*.01,(g*self.w)[self.keep]]
    def derivative(self,v,h=3.e-6):
        D=np.eye(len(v))*h
        return np.column_stack([(self.value(v+d)-self.value(v-d))/(2.*h)for d in D])
    def optimize(self,target):
        f=self.value;D=self.derivative
        norm=10. if self.mode=='A' else 200.
        target=float(target)
        cache={}
        def model(x,der):
            key=x.tobytes(),der
            if key not in cache:
                try:cache[key]=D(x) if der else f(x)
                except ArithmeticError:
                    if der:cache[key]=np.zeros((len(self.keep)+2,len(x)))
                    else:cache[key]=np.r_[1.e5,target,-100.*np.ones(len(self.keep))]
            return cache[key]
        cons=[dict(type='eq',fun=lambda x:norm*(model(x,False)[1]-target),
                jac=lambda x:norm*model(x,True)[1]),
          dict(type='ineq',fun=lambda x:model(x,False)[2:],jac=lambda x:model(x,True)[2:])]

        lo=np.array([.01 if self.s==10 else -20.,-20.,-20.,.20,.0,.20,-1.,.0])[:len(self.ids)]
        hi=np.array([20.,20.,20.,1.e2,1.e2,1.e2,1.,1.])[:len(self.ids)]
        bounds=list(zip((lo-self.x[self.ids])/self.l,(hi-self.x[self.ids])/self.l))
        s=minimize(lambda x:100.*model(x,False)[0],np.zeros(len(self.ids)),jac=lambda x:100.*model(x,True)[0],
               method='SLSQP',bounds=bounds,constraints=cons,options=dict(maxiter=120,ftol=1.e-12))
        v=s.x
        F=f(v);A=D(v,1.5e-6);g=A[0];b=A[1]
        act=np.where(F[2:]<5.e-6)[0]
        B=A[2:][act]
        U=null_space(b[None]);mult=nnls(U.T@B.T,U.T@g)[0] if len(act) else np.empty(0)
        grad=g-B.T@mult
        price=float((grad@b)/(b@b))
        err=float(np.linalg.norm(grad-b*price,np.inf))
        y=self.real(v);r,c,u=trace(y,self.i,self.s,16,32,0.)
        y[6]=10.*u[21]
        mask=np.array(self.keep)[act]
        shift=float(-sag(.01*y[0],6.25**2)) if self.s==0 else 0.
        return y,dict(target=target,success=bool(s.success),message=str(s.message),iterations=int(s.nit),calls=int(self.calls),
           actual=F[1],merit=F[0],slack_16_64=min(c),score_16_64=r@r,A=u[16],EFL=u[9],fc=u[10],rays_min_cos=u[18],
           valid=bool(min(c)>=-1.e-11 and abs(target-F[1])<2.e-7 and u[19]>=-1.e-12),
           active=mask.tolist(),multipliers=(mult*self.w[mask]).tolist(),profile_derivative=price,stationarity=err,
           max_pupil_shift_mm=shift,point=y.tolist())


def run(src,tag,mode='A',slot='auto'):
    y,i,s=load(src)
    if slot!='auto':s=int(slot)
    if mode=='A':
        a0=trace(y,i,s)[2][16]
        goals=np.array([.595,.65,.7,.732,.75,.80,.85,.90,.95,.99,1.,1.00008,1.01,1.025,1.05,1.10,1.15,1.184,1.22,1.30])
        plans=[[a0,a0-1.e-4,a0+1.e-4],sorted(goals[goals<a0],reverse=True),sorted(goals[goals>a0])]
    else:
        plans=[[y[0]*.01, .005,.004,.003,.002,.001,.0005,0.,-.00005,-.0005,-.001,-.002,-.003,-.004,-.005,-.007,-.01]]
    runs=[];t=time.monotonic()
    for k,goal in enumerate(plans):
        z=y.copy()
        for a in goal:
            obj=Arm(z,i,s,mode)
            try:x,u=obj.optimize(a)
            except (ArithmeticError,ValueError):break
            u['chart']=k
            runs.append(u)
            print(tag,a,u['score_16_64'],round(u['profile_derivative'],9),u['active'],u['valid'],u['stationarity'],flush=True)
            if u['valid']:z=x
    assert runs
    out=dict(src=src,slot=int(s),mode=mode,elapsed=time.monotonic()-t,physical=[names[k]for k in i],rows=runs)
    if mode=='A':out.update(slope_fd=(runs[2]['score_16_64']-runs[1]['score_16_64'])*5000.)
    P.joinpath(tag+'_profile.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])

