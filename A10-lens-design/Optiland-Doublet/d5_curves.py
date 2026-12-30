"""Pseudo-arclength continuation of *finite-ray* observables.

Fix five independent linear combinations of real image projections. Follow
both signs of the remaining tangent, not a single-valued function of one
curvature or one material. Locate zeros of the last projected derivative.
"""
from d5_modes import *
import time,hashlib

def norm(v):return float(np.linalg.norm(v))

# Physical coordinates include surface powers and two log-thicknesses.
def point(x,i):
    n,m,q,p,y,z,E,g,U=encode(x,i)
    return np.array([p,y,z,np.log(E),np.arcsinh(25*g),np.log(U)])

def reconstruct(u,i,F,frac=.5):
    p,y,z,E,g,U=u
    b=decode((*G[i,1],V[i[0]]/V[i[1]],p,y,z,np.exp(E),np.sinh(g)/25,np.exp(U)),F)
    b[7]=frac
    return b

def row_space(normal):
    a=np.eye(len(normal))
    v=normal/norm(normal)
    q,r=np.linalg.qr(v[:,None],mode='complete')
    return q[:,1:].T

class Beam:
    def __init__(self,x,i,s,n=4,m=7):
        self.x=x.copy()
        self.i=i
        self.s=int(s)
        self.f=100+x[8]
        self.n,self.m=n,m
        self.P=base(n,m)[0]
        self.anchor=point(x,i)
        self.calls=0
        self.start=self.info(self.anchor)
        self.coord=self.start[0][:6].copy()
        self.unit=np.eye(6)
    def info(self,u):
        self.calls+=1
        with np.errstate(all='ignore'):
            x=reconstruct(u,self.i,self.f,self.x[7])
            if not np.all(np.isfinite(x)) or np.max(np.abs(x))>1.e4:raise ArithmeticError('singular')
            r,g,d=trace(x,self.i,self.s,self.n,self.m)
        x[6]=d[21]*10.
        return self.P@r,float(r@r),g,r,x
    def jet(self,u,central=False):
        a=self.info(u);h=5.e-6 if central else 2.e-7
        D=[]
        for b in self.unit*h:
            try:r=self.info(u+b)[3]
            except ArithmeticError:
                D.append((a[3]-self.info(u-b)[3])/h);continue
            if central:
                try:l=self.info(u-b)[3];D.append((r-l)/(h*2.));continue
                except ArithmeticError:pass
            D.append((r-a[3])/h)
        return a,np.asarray(D).T
    def projections(self,kind):
        a,D=self.jet(self.anchor,True)
        d=self.P[:6]@D
        if kind=='radial':
            direction=self.coord
            F=self.P[:6]
        elif kind=='field':
            direction=self.coord.copy();direction[:4]=0.
            F=self.P[:6]
        elif kind.startswith('svd'):
            j=int(kind[3:]);U,_,_=np.linalg.svd(D,full_matrices=False)
            direction=self.unit[j]
            F=U.T
        elif kind.startswith('mode'):
            direction=self.unit[int(kind[4:])]
            F=self.P[:6]
        elif kind.startswith('weak'):
            j=int(kind[4:])
            e,s,v=np.linalg.svd(d)
            direction=e[:,j]
            F=self.P[:6]
        elif kind.startswith('random'):
            direction=np.random.default_rng(int(kind[6:])).normal(size=6)
            F=self.P[:6]
        else:raise ValueError(kind)
        return row_space(direction)@F,(direction/norm(direction))@F

    def march(self,kind,sign,step=.023,maxsteps=85,limit=.012,wall=.001):
        B,l=self.projections(kind)
        s0=self.info(self.anchor)
        target=B@s0[3]
        loss0=l@s0[3]
        p=self.anchor.copy();initial=self.calls
        a,J=self.jet(p,True)
        Q=np.vstack((B,l))
        D=Q@J
        T=np.linalg.svd(D[:5])[2][-1]
        T*=sign*(1. if D[5]@T>=0. else -1.)
        out=[];arclength=0.;termination='budget'
        def record():
            vals,cost,slack,r,x=a
            U=Q@J
            tangent_scale=float(U[5]@T)
            slope=float(2*r@(J@T))
            return np.r_[cost,slack.min(),float(l@r),tangent_scale,slope,arclength,
                         norm(B@r-target),np.linalg.svd(U[:5],compute_uv=False)[-1],
                         x,vals,norm(p-self.anchor)]
        out.append(record())
        h=step
        while len(out)<=maxsteps:
            q=p+h*T;z=q.copy()
            accepted=False;reason='correction'
            try:
                for j in range(8):
                    b,K=self.jet(z)
                    e=np.r_[B@b[3]-target,T@(z-q)]
                    A=np.vstack((B@K,T))
                    if norm(e)<2.e-10:
                        accepted=True;break
                    delta=np.linalg.solve(A,e)
                    if norm(delta)>.75*h:break
                    z-=delta
                if accepted:
                    if min(b[2])<-wall:
                        reason='inequality '+str(int(np.argmin(b[2])))
                        accepted=False
                    if b[1]>limit:reason='loss';accepted=False
                if accepted:
                    # Align orientation by parallel transport across the fold.
                    v=np.linalg.solve(A,self.unit[-1])
                    v/=norm(v)
                    if v@T<.75:accepted=False;reason='turn'
            except (ArithmeticError,np.linalg.LinAlgError) as ex: reason='trace '+str(ex);accepted=False
            if not accepted:
                h*=.43
                if h<step*1.e-4:termination=reason;break
                continue
            arclength+=norm(z-p)
            c=float(v@T)
            p,T,a,J=z,v,b,K
            out.append(record())
            if len(out)>12 and norm(p-self.anchor)<.5*h:termination='loop';break
            h=min(2.6*step,h*(1.31 if c>.98 and j<=4 else .72 if c<.89 else 1.))
        s=np.array(out)
        turns=np.flatnonzero(s[1:,3]*s[:-1,3]<0.)+1
        descent=np.flatnonzero((s[1:,4]>=0)&(s[:-1,4]<0.))+1
        ok=(s[:,1]>=-1.e-10)&(s[:,-1]>.005)
        row=dict(kind=kind,orientation=sign,size=len(s),reason=termination,start=float(s[0,0]),length=arclength,
            farthest=float(s[:,-1].max()),slope_change=turns.tolist(),stationary=descent.tolist(),
            max_projection_error=float(s[:,6].max()),initial=float(loss0),end=float(s[-1,2]),lowest=float(s[ok,0].min())if ok.any()else None,
            calls=self.calls-initial)
        return s,row

def run(key='d4plane10',dst='d5_fold',kinds='radial,field,mode0,mode1,mode2,mode3,mode4,mode5,svd5,weak5',step='.025',steps='80',cost='.014',wall='.001'):
    t=time.monotonic();x,i,s=load(key)
    beam=Beam(x,i,s)
    baseinfo,J=beam.jet(beam.anchor,True)
    B=beam.P[:6]@J
    print(key,'scores',baseinfo[:2],'sigma',np.linalg.svd(B,compute_uv=False),'residual gradient',norm(2*J.T@baseinfo[3]),flush=True)
    rows=[];arr=[]
    for kind in kinds.split(','):
        for sign in (1,-1):
            y,r=beam.march(kind,sign,float(step),int(steps),float(cost),float(wall))
            print(kind,sign,'N',len(y),r['reason'],round(r['length'],4),'fold',r['slope_change'],'stationary',r['stationary'],'min',r['lowest'],flush=True)
            rows.append(r);arr.append(y)
    np.savez_compressed('runs/'+dst+'.npz',*arr)
    Path('runs/'+dst+'.json').write_text(json.dumps(dict(reference=key,steps=int(steps),initial_step=float(step),wall=float(wall),
        maxcost=float(cost),pupil=[beam.n,beam.m],evaluations=beam.calls,seconds=time.monotonic()-t,
        jac=B.tolist(),sigma=np.linalg.svd(B,compute_uv=False).tolist(),
        columns=['cost','min_slack','free_moment','moment_derivative','cost_derivative','length','constraint_norm','sigma_min','x[9]','projections[9]','distance'],rows=rows),indent=1)+'\n')

if __name__=='__main__':run(*sys.argv[1:])
