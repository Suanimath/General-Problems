"""DG12. Damped constrained steps in the exact three-line glass hull.
The relaxed points only seed catalog projection. They cannot be submitted.
"""
from ledger import *

def constraints(z,clear,grad,L,pv=0,sign=1.,chief=None):
    gap,G,r=clearance(z,clear,grad,L.buff)
    # Restore the strict common cylinder with a C1 extension on infeasible seeds.
    a=np.r_[gap-L.margin,z[18]-3.1,sign*z[pv]-.10001]
    A=np.vstack([G,EYE[18],sign*EYE[pv]]) if grad else None
    if L.cyl:
        h,B=hinges(z,clear,grad,L.buff,L.margin)
        h[-10:]*=10.
        a=np.r_[a,h]
        if grad:
            B[-10:]*=10.
            A=np.vstack([A,B])
    if getattr(L,'shop',None):
        center,edge,dist=L.shop
        if center:
            a=np.r_[a,z[DI[GLASS]]-center]
            if grad:A=np.vstack([A,EYE[DI[GLASS]]])
        if edge:
            a[GLASS]-=edge-L.margin
            if L.cyl:a[12+GLASS]-=edge-L.margin
        if dist:
            target=L.f*np.tan(np.deg2rad([9.8,14.]))
            e=chief[1:3,1,0]-target
            a=np.r_[a,target*dist-e,target*dist+e]
            if grad:A=np.vstack([A,-chief[1:3,1,1:],chief[1:3,1,1:]])
    return a,A

def view(Y,e,beta,L=None):
    main,_=e.channels(Y)
    if beta>0.:
        poly,_=e.polychromatic(Y)
        main=np.vstack([main,poly*np.sqrt(beta)])
    if hasattr(L,"supplement"):main=L.supplement(main,Y,e)
    return main

def pencil(Y,beta):
    """Small bundle of nonlinear test rays relative to their measured chiefs."""
    R=Y[:,3:]-Y[:,[0,1,1,1,2,2,2]]
    R[:,0]*=np.sqrt(2.)
    a=R.reshape(-1,R.shape[-1])/np.sqrt(27.)
    if beta>0.:
        C=Y[:,1:3,1,:]
        a=np.vstack([a,(C-C.mean(axis=0)).reshape(-1,C.shape[-1])*np.sqrt(beta/9.)])
    return a

def probe(z,e,L,pv,sign):
    v=[];cover=[]
    for k in range(3):
        a,b=trace(z,np.ascontiguousarray(e.bun[e.small]),k,False)
        v.append(a)
        cover.append(b[106::26])
    clear=np.max(cover,axis=0)[:,None]
    return pencil(np.array(v),L.beta)[:,0],constraints(z,clear,False,L,pv,sign,v[0])[0]

class Parameter:
    def __init__(self,z,L,relaxed,unlock,material_scale=1.,pivot=7):
        self.P=P=Parameterization(z,L.f,L.free,pivot=pivot)
        self.relaxed=relaxed;self.L=L
        if unlock:
            for i,j in enumerate(P.var):
                if j in unlock:
                    r=max(abs(P.lo[i]),abs(P.hi[i]));P.lo[i]=-r;P.hi[i]=r
        d=len(P.var);self.d=d
        C,W,h=polytope(d)
        if relaxed:
            self.C=C.copy()
            self.origin=optics(z)@TRANSFORM.T
            h=h+W@self.origin.ravel()
            self.offset=np.r_[P.lo/P.units,-P.hi/P.units,h]
            self.C[d:]*=material_scale
            self.scale=material_scale
            self.start=np.r_[P.x0/P.units,np.zeros(18)]
        else:
            self.C=C[:d,:2*d].copy()
            self.start=P.x0/P.units
            self.offset=np.r_[P.lo/P.units,-P.hi/P.units]
        self.nu=len(self.start)
        self.box=self.C.T.copy()
    def decode(self,x,grad):
        P=self.P
        z=P.z0.copy()
        z[P.var]=np.clip(x[:self.d]*P.units,P.lo,P.hi)
        if self.relaxed:z[19:]+=((x[self.d:]*self.scale).reshape(6,3)@REVERT.T).T.ravel()
        z,M=focus(z,P.f,z[18] if P.free else 0.,grad,P.pivot)
        if not grad:return z,None
        D=M[:,P.var]*P.units[None,:]
        if self.relaxed:
            B=(M[:,19:].reshape(37,3,6).transpose(0,2,1)@REVERT)*self.scale
            D=np.concatenate([D,B.reshape(37,18)],axis=1)
        return z,D

def substep(Q,g,C,v,B,h,rho,slack=True):
    """Elastic lower bounds h+B d>=0 with a single nonnegative slack.
    Negative slack cannot minimize this QP, since it shrinks the feasible set.
    """
    n=len(g);m=len(h)
    if slack:
        H=np.zeros((n+1,n+1));H[:n,:n]=Q;H[-1,-1]=rho*rho
        A=np.zeros((n+1,len(v)+m));A[:n,:len(v)]=C;A[:n,len(v):]=B.T
        A[-1,len(v):]=1.
        q=np.zeros(n+1);q[:n]=-g
        y=quadprog.solve_qp(H,q,A,np.concatenate([v,-h]))[0]
        return y[:-1]
    A=np.column_stack([C,B.T])
    return quadprog.solve_qp(Q,-g,A,np.concatenate([v,-h]))[0]

def penalty(h,rho):return rho*rho*max(0.,-float(np.min(h)))**2
def run_local(L,z0,steps,which='6b',rim=5,relaxed=False,unlock=(),mu=.003,trust=.12,
              correction='pencil',extra=False,material_scale=.5,tag='shape',nj=10000,keep_log=False,pivot=7,lift=None):
    t=process_time();e=samples(which,rim)
    P=Parameter(np.array(z0),L,relaxed,unlock,material_scale,pivot)
    sign=P.P.sign[pivot]
    current=P.start.copy()
    fast=L.engine(L,e,pivot,sign) if getattr(L,"engine",None) else None
    log=[];invalid=0;ok=0;nq=0;values=0;jacs=0;probes=0
    repair=bool(correction);capture=Probe(e)
    def available(tests=1,deriv=0):
        return (values+tests<=steps and jacs+deriv<=nj and
                L.available((values+tests)*e.packet+probes*30+tests*30*repair,(jacs+deriv)*e.packet))
    def work(x,grad=False):
        z,D=P.decode(x,grad)
        if fast is not None:y,h,G,v=fast.work(z,grad,grad and repair)
        else:
            Y,clear,meta=e.real(z,grad,capture if grad and repair else None)
            y=view(Y,e,L.beta,L)
            h,G=constraints(z,clear,grad,L,pivot,sign,Y[0])
        a=y[:,0]
        val=a@a+penalty(h,trust)
        if lift is not None:val+=lift.value(z)
        if not grad:return val,z
        if fast is None:v=pencil(np.stack(capture.values).reshape(3,len(e.small),2,-1),L.beta) if repair else None
        A=y[:,1:]@D
        return val,a,z,A,h,G@D,((v[:,0],v[:,1:]@D) if repair else None)
    if not available():return None
    status='run'
    try:
        values+=1;val,z=work(current)
        while available(1,1):
            jacs+=1;val,a,z,A,h,B,aux=work(current,True)
            Q=A.T@A;g=A.T@a
            low=P.offset-P.box@current
            corr_mu=max(.0004,mu*.8)
            if repair:
                y,E=aux;G=E.T@E
            accept=False
            while available(1):
                H=Q.copy();H.flat[::P.nu+1]+=mu*mu
                nq+=1
                try:
                    if lift is not None:step=lift.step(z,P,H,g,low,B,h,trust)
                    else:step=substep(H,g,P.C,low,B,h,trust)
                except ValueError:
                    mu*=4.
                    if mu>.5:status='step_failed';break
                    continue
                lin=a+A@step
                improve=val-lin@lin-penalty(h+B@step,trust)
                if lift is not None:improve-=lift.model(z,P,step)
                if improve<=max(1.e-17,1.e-12*val) or mu>50.:
                    status='stationary';break
                values+=1
                ratio=-1.;score=None;corr=0.
                try:
                    cand=current+step
                    if repair:
                        v,_=P.decode(cand,False)
                        probes+=1
                        Y,hr=fast.probe(v) if fast is not None else probe(v,e,L,pivot,sign)
                        delta=Y-y-E@step
                        M=G.copy();M.flat[::P.nu+1]+=max(mu*.75,.0005)**2
                        nq+=1
                        try:
                            if lift is None:adj=substep(M,E.T@delta,P.C,P.offset-P.box@cand,B,hr,trust)
                            else:
                                d=P.d
                                adj=np.zeros_like(cand)
                                adj[:d]=substep(M[:d,:d],E[:,:d].T@delta,P.C[:d,:2*d],
                                                (P.offset-P.box@cand)[:2*d],B[:,:d],hr,trust)
                            if np.linalg.norm(adj)<max(np.linalg.norm(step)*.6,.03):
                                cand+=adj;corr=np.linalg.norm(adj)
                        except ValueError:pass
                    score,cur=work(cand)
                    ratio=(val-score)/improve
                except ArithmeticError:invalid+=1
                if keep_log:log.append([values,val,score,mu,ratio,improve,min(h),np.linalg.norm(step),corr])
                if ratio>.001:
                    accept=True;ok+=1;val=score;z=cur;current=cand
                    if ratio>.8:mu=max(.000001,mu*.5)
                    elif ratio<.2:mu*=2.
                    break
                mu*=3.
            if not accept:break
        out=dict(z=z,train=val)
    except (ArithmeticError,ValueError,np.linalg.LinAlgError) as ex:
        out=dict(issue=str(ex));status='error'
    out.update(history=log,cost=dict(forward_rays=values*e.packet+30*probes,
               derivative_rays=jacs*e.packet,value=values,jac=jacs,probes=probes,nqp=nq,
               accepted=ok,invalid=invalid,status=status,cpu=process_time()-t))
    if lift is not None:out['cost'].update(lift=lift.stats())
    L.charge(*record_cost(out),dict(stage=tag,which=which,spent=summary(out)))
    return out
def snap(z,L,pivot=7):
    v=z.copy()
    v[:10]=np.where(abs(v[:10])<.1,np.where(v[:10]<0.,-.1,.1),v[:10])
    v,_=focus(v,L.f,z[18]-parax(z)[1] if L.free else 0.,False,pivot)
    return v

def pilot():
    root=DATA/'DG12';guard=Guard(root)
    groups=[('DG06',35),('DG11',35),('DG11',38),('DG11',9),('DG05',6),('DG05',0),('DG06',12),('DG04',3)]
    for j,(exp,num) in enumerate(groups):
        src=read(DATA/exp/f'trial_{num}.json')
        x=src['full_grid']
        z=np.array(x['z']);g=np.array(x['ids'])
        for k,(relax,unlock,corr) in enumerate(product([False,True],[(),(3,6,8,9)],[True,False])):
            i=j*8+k;p=root/f'trial_{i}.json'
            if p.exists():continue
            L=Ledger(Cap(),guard,beta=.055)
            t=run_local(L,z,90,relaxed=relax,unlock=unlock,correction=corr,keep_log=True,pivot=0)
            y=dict(source=[exp,num],relax=relax,unlock=unlock,correction=corr,start=z,ids=g,stage=t)
            if 'z' in t:
                v=t['z']
                a=straight(v,g,free=True,k=6)
                y['diagnosis']=dict(pure=a['pure'],max_poly=max(a['poly_um']),smallest=a['smallest'])
                if not relax:
                    w=snap(v,L,0)
                    L.take(L.score(w,g))
                    if L.best is None or unlock:
                        res=run_local(L,w,33,mu=.001,correction=corr,pivot=0)
                        if res and 'z' in res:L.take(L.score(res['z'],g))
                print(i,t['cost']['accepted'],t['cost']['jac'],round(1e6*a['pure'],5),round(max(a['poly_um']),3),round(t['cost']['cpu'],4),flush=True)
            else:print(i,t.get('issue'),flush=True)
            y.update(L.finish());save(p,y);guard.tick(i+1,64)
    export(root)
if __name__=='__main__':pilot()
