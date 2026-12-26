"""Two-sided catalogue replacement with a shared, constrained geometry model.
All merit values here are for construction. Commitments are scored separately.
"""
from half_starts import *
from continuous import Parameter
from catalog_search import canonical
from dataclasses import dataclass
import pairing,quadprog,shear

@dataclass
class Slices:
    half:np.ndarray
    ids:np.ndarray
    residual:np.ndarray
    slack:np.ndarray
    distance:np.ndarray
    stats:dict

def nearby(indices,style=0):
    """Rows in optical space. Catalogue aliases are collapsed here only."""
    r=unique()
    scale=np.array([[1.,1.,.4],[1.,.5,.06],[.45,.8,.4],[1.,1.,1.]])[style%4]
    x=(catalog()[0][r][None,:,:]-indices[:,None,:])@TRANSFORM.T
    u=np.sum((x*scale)**2,axis=-1)
    perm=np.argsort(u,axis=1,kind='stable')
    return r[perm],np.take_along_axis(u,perm,axis=1)

def triples(h,count=240,width=10,style=0,mode='joint'):
    g,d=nearby(h[9:].reshape(3,3).T,style)
    if mode=='nearest':return g[:,:1].T,d[:,0].reshape(3,-1).sum(axis=0),1
    if mode=='single':
        # The first row is the nearest anchor. Every further row changes one slot.
        m=min(width,len(g[0]))
        sel=np.zeros((1+3*(m-1),3),int)
        for j in range(3):sel[1+j*(m-1):1+(j+1)*(m-1),j]=np.arange(1,m)
        cost=d[np.arange(3),sel].sum(axis=1)
        return g[np.arange(3),sel],cost,len(sel)
    m=min(width,len(g[0]))
    cost=d[0,:m,None,None]+d[1,None,:m,None]+d[2,None,None,:m]
    choose=np.argsort(cost,axis=None,kind='stable')[:count]
    return g[np.arange(3),np.stack(np.unravel_index(choose,cost.shape),axis=-1)],cost.ravel()[choose],m**3

def mechanical_fit(h,n,kind,incident,power=.8,length=.4):
    """Prevent exchange from destroying a short air gap. For a complete
    matrix, thickness t0 takes up a shortfall when possible, analytically.
    """
    shape=hm.variables(hm.refit(h,n,power,length))
    shape[:,:3]=np.sign(h[1:4])*np.maximum(abs(shape[:,:3]),.1001)
    shape[:,3:]=np.clip(shape[:,3:],.251,20.)
    if kind=='ray':return shear.factor(hm.matrix(h),shape,h[6],n,incident,False)
    if kind!='full':raise ValueError('transport')
    H=hm.matrix(h)
    a=hm.factor(H,shape,n,False)
    low=(a[:,6]<.301)|(a[:,6]>50.)
    if not low.any():return a
    # B = U11*(r0+g*(1-p1*r0)) + U12*(1-p1*r0).
    u=a[low].copy()
    u[:,0]=u[:,1]=u[:,4]=u[:,5]=u[:,6]=0.
    V=hm.matrix(u)
    with np.errstate(divide='ignore',invalid='ignore'):
        k=np.clip(a[low,6],.301,49.7)+V[:,1]/V[:,0]
        p1=.01*(1.-n[low,0])*shape[low,0]
        t0=n[low,0]*(H[1]/V[:,0]-k)/(1.-k*p1)
    shape[low,3]=t0
    a[low]=hm.factor(H,shape[low],n[low],False)
    return a

class Plane:
    """Gauss-Newton metric at one anchor, V(x)=|r+Jx|²+mu²|x|²+rho²s².
    Local box bounds are exact in x. Common-cylinder and distortion are
    linearized with one nonnegative elastic violation (optimal even if free).
    """
    def __init__(self,L,z,which='5c',mu=.00036,rho=.12,tau=.00017,pivot=0):
        self.L=L
        self.meter=L.meter
        if L.real_stop:raise ValueError('use nominal footprint for screening')
        self.P=P=Parameter(np.asarray(z),L,False,(),pivot=pivot)
        self.pv=pivot;self.sign=P.P.sign[pivot]
        self.packet=L.packet(which,5,pivot,self.sign)
        self.z,D=P.decode(P.start,True)
        self.f,self.bfl,_=parax(self.z)
        self.defocus=self.z[18]-self.bfl
        y,h,G,_=self.packet.work(self.z,True)
        self.a=hm.half(self.z);self.b=hm.half(self.z,True)
        self.r=y[:,0]
        self.J=y[:,1:]@D
        self.h=self.extended(h,self.z)
        self.C=np.vstack([P.box,G@D])
        self.rho=rho;self.mu=mu;self.tau=tau
        self.Q=self.J.T@self.J+(mu**2)*np.eye(P.nu)
        self.H=np.eye(P.nu+1);self.H[:-1,:-1]=self.Q;self.H[-1,-1]=rho**2
        self.slack=np.r_[np.zeros(P.box.shape[0]),np.ones(len(h))]
        self.A=np.vstack([self.C.T,self.slack])
        self.JT=self.J.T.copy()
        self.nqp=0
        self.origin=self.step(self.r,self.h)
    def extended(self,h,t):
        P=self.P
        x=t[P.P.var].copy()
        x[-1]=self.defocus
        return np.concatenate([P.box@(x/P.P.units)-P.offset,h])
    def step(self,r,h):
        self.nqp+=1
        x,_,_,_,y,_=quadprog.solve_qp(self.H,np.r_[-self.JT@r,0.],self.A,-h)
        p=x[:-1]
        E=r+self.J@p
        val=E@E+(self.mu**2)*(p@p)+(self.rho*x[-1])**2
        if not np.isfinite(val):raise ValueError('nonfinite prediction')
        return dict(value=val,step=p,y=np.maximum(y,0.),elastic=x[-1])
    def adjust(self,t,step,scale=1.):
        # Retract the updated shape to the exact focal surface.
        P=self.P.P
        x=t[P.var].copy();x[-1]=t[18]-parax(t)[1]
        x=np.clip(x+scale*P.units*step,P.lo,P.hi)
        v=t.copy()
        v[P.var]=x
        from dgopt import focus
        v,_=focus(v,self.L.f,v[18],False,self.pv)
        return v
    def sides(self,right,kind='full',count=240,width=10,style=0,mode='joint',power=.8,length=.4):
        own=self.b if right else self.a
        ids,dist,cost=triples(own,count,width,style,mode)
        self.meter.algebra('triple',cost)
        incident=shear.ray_for_right(self.a,self.b) if right else (1.,0.)
        opt=hm.catalog_planes(ids)
        tr=mechanical_fit(own,opt,kind,incident,power,length)
        selected=[];R=[];S=[]
        # Relax box clipping for initial partials. The step model accounts
        # for their excursions. Actual nominations enforce the real box.
        allowed=(np.all(np.isfinite(tr),axis=1)&(np.max(abs(tr[:,:5]),axis=1)<9.)&
                 (np.min(tr[:,5:9],axis=1)>.06)&(np.max(tr[:,[5,7,8]],axis=1)<22.))
        if not right:allowed&=tr[:,0]>.01
        j=hm.join(self.a,tr,self.z[18]) if right else hm.join(tr,self.b,self.z[18])
        for k,y,h in evaluated(self.packet,j,np.flatnonzero(allowed)):
            if not np.isfinite(y).all() or not np.isfinite(h).all():continue
            R.append(y[:,0]-.5*self.r)
            S.append(self.extended(h,j[k])-.5*self.h)
            selected.append(k)
        if not selected:raise ArithmeticError('no viable right slices' if right else 'no viable left slices')
        meta=dict(triples=len(ids),allowed=allowed.sum(),valid=len(selected),nearest=selected[0]==0,
                  right=right,transport=kind,mode=mode,style=style)
        return Slices(tr[selected],ids[selected],np.array(R),np.array(S),dist[selected],meta)

    def solve_pairs(self,a,b,keep=20,limit=360,rule='vector',seen=(),single=False):
        """Select a finite list by a damped projection, then constrained QPs.
        'bound' concerns the selected linearized model, never the true optics.
        """
        m,n=len(a.ids),len(b.ids)
        pa=a.distance*(self.tau**2);pb=b.distance*(self.tau**2)
        model=None
        mode=getattr(self.L,'interaction',None)
        if mode is not None and rule=='vector' and not single:
            import cross_fit
            model=cross_fit.measured(self,a,b,mode)
        self.meter.algebra('pairs',m*n)
        adaptive=getattr(self.L,'adaptive_price',None)
        if adaptive is not None:
            import cone_fit
            require(model is None and rule=='vector' and not single,'adaptive envelope setup')
            low,I,J,record=cone_fit.shortlist(self,a,b,limit,pa,pb,refine=adaptive)
        elif model is not None:
            low,I,J,record=cross_fit.shortlist(self,model,a,b,limit,pa,pb)
            record['calibration']=model.report
        elif rule=='scalar':
            def part(x):
                v=[]
                for r,h in zip(x.residual,x.slack):
                    try:t=self.step(r+.5*self.r,h+.5*self.h)['value']
                    except (ValueError,np.linalg.LinAlgError):t=1.e6
                    v.append(t)
                return np.array(v)
            scalar=(part(a)+pa)[:,None]+(part(b)+pb)[None,:]-self.origin['value']
            where=np.argsort(scalar,axis=None,kind='stable')[:limit]
            I,J=np.unravel_index(where,scalar.shape)
            low=scalar[I,J]
            record=dict(full=m*n,rechecked=m*n)
        elif rule in ('vector','unpriced','uncompensated'):
            y=self.origin['y']if rule=='vector' else np.zeros(len(self.h))
            if rule=='uncompensated':
                A,B=a.residual,b.residual
                u=v=np.zeros(1)
            else:
                A,B,u,v=pairing.profile(a.residual,b.residual,self.J,self.mu,
                                     y,self.C,a.slack,b.slack)
                u=u-(y@self.slack/self.rho)**2
            low,I,J,record=getattr(self.L,'nearest',pairing.nearest)(A,B,limit,u+pa,v+pb)
        else:raise ValueError(rule)
        rows=[];fail=0;hit=0
        for k,(i,j,d) in enumerate(zip(I,J,low)):
            if single and (not a.stats['nearest'] or not b.stats['nearest'] or (i!=0 and j!=0)):continue
            ids=np.r_[a.ids[i],b.ids[j,::-1]]
            if tuple(ids.tolist())in seen:continue
            hit+=1
            try:
                r=a.residual[i]+b.residual[j]
                if model is not None:r+=model.correction(i,j)
                step=self.step(r,a.slack[i]+b.slack[j])
            except (ValueError,np.linalg.LinAlgError):
                fail+=1;continue
            value=step['value']+pa[i]+pb[j]
            if rule in ('vector','unpriced') and d>value+5.e-10*max(1.,value):
                raise RuntimeError('invalid QP lower bound')
            # Preserve the ordering specified by the ablation.
            pred=value if rule in ('vector','unpriced') else d
            rows.append(dict(rank=k,index=(i,j),ids=ids,
                  z=hm.join(a.half[i],b.half[j],self.z[18]),score=pred,qp=value,
                  lower=d,step=step['step'],slack=step['elastic']))
        rows=sorted(rows,key=lambda q:q['score'])[:keep]
        frontier=record['adaptive']['lower_frontier'] if adaptive is not None else low[-1]
        proof=(rule in ('vector','unpriced')and fail==0 and len(rows)>0 and
               (len(I)==m*n or (len(rows)==keep and rows[-1]['qp']<frontier-1.e-12)))
        note=dict(a=a.stats,b=b.stats,rank=rule,profile=record,success=len(rows),
            rejected=fail,valid=hit,qp=self.nqp,verified_model_topk=bool(proof),
            last=float(frontier),price=float(self.origin['y'].sum()),mu=self.mu,tau=self.tau)
        return rows,note

    def measure(self,t):
        y,h,_,_=self.packet.work(t)
        return y[:,0],self.extended(h,t)
    def correct(self,row,n=2):
        # Shared chord iteration. No new derivative evaluations in this loop.
        # The second and later steps use measured residuals, only J stays fixed.
        z=row['z'];step=row['step'];best=None
        for it in range(n+1):
            try:
                t=z if it==0 else self.adjust(z,step)
                y,h=self.measure(t)
                violation=max(0.,-float(np.min(h)))
                loss=y@y+(self.rho*violation)**2
                if not np.isfinite(loss):continue
                if best is None or loss<best['value']:
                    best=dict(z=t,ids=row['ids'],value=loss,depth=it,initial=loss if best is None else best['initial'],
                              model=row['score'],rank=row['rank'],error=violation)
                if it>0 and it<n:
                    z=t;step=self.step(y,h)['step']
            except (ArithmeticError,ValueError,np.linalg.LinAlgError):pass
        return best

def exchange(L,z,*,how='joint',transport='left',count=200,width=10,style=0,keep=24,
             k=400,power=.8,length=.4,which='5c',mu=.00036,tau=.00017,seen=(),passes=2):
    mode=how if how in ('single','nearest') else 'joint'
    rule=how if how in ('scalar','uncompensated','unpriced') else 'vector'
    P=Plane(L,z,which=which,mu=mu,tau=tau)
    def side(right):
        kind='ray' if (transport=='both' or (not right and transport=='left')) else 'full'
        return P.sides(right,kind,count,width,style,mode,power,length)
    a,b=side(False),side(True)
    if mode=='single':k=len(a.ids)*len(b.ids)
    rows,info=P.solve_pairs(a,b,keep,k,rule,seen=seen,single=(mode=='single'))
    if getattr(L,'calibration',None) is not None:
        from secant_fit import calibrated
        corrected,details=calibrated(P,rows,passes,L.calibration)
        info['calibration']=details
    elif hasattr(P.packet,'work_many'):
        corrected=correction_packets(P,rows,passes)
    else:
        corrected=[]
        for row in rows:
            x=P.correct(row,passes)
            if x is not None:corrected.append(x)
    info.update(corrected=len(corrected),nqp=P.nqp,power=power,length=length,anchor=P.origin['value'])
    return sorted(corrected,key=lambda r:r['value']),info


def correction_packets(P,rows,n):
    """Only within a pass, all chord updates are independent optical calls."""
    if not rows:return []
    z=[v['z'] for v in rows]
    steps=[v['step'] for v in rows]
    best=[None]*len(rows)
    for it in range(n+1):
        todo=[];ordinals=[]
        for i in range(len(rows)):
            try:t=z[i] if it==0 else P.adjust(z[i],steps[i])
            except (ArithmeticError,ValueError,np.linalg.LinAlgError):continue
            todo.append(t)
            ordinals.append(i)
        for j,y,h in evaluated(P.packet,todo,np.arange(len(todo))):
            i=ordinals[j]
            row=rows[i];t=todo[j]
            try:
                y=y[:,0];h=P.extended(h,t)
                violation=max(0.,-float(np.min(h)))
                loss=y@y+(P.rho*violation)**2
                if not np.isfinite(loss):continue
                if best[i] is None or loss<best[i]['value']:
                    best[i]=dict(z=t,ids=row['ids'],value=loss,depth=it,
                                  initial=loss if best[i] is None else best[i]['initial'],
                                  model=row['score'],rank=row['rank'],error=violation)
                if it>0 and it<n:
                    z[i]=t;steps[i]=P.step(y,h)['step']
            except (ArithmeticError,ValueError,np.linalg.LinAlgError):pass
    return [b for b in best if b is not None]

