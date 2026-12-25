"""C19. Single physical correction after a shared nominal inverse solve."""
from dataclasses import asdict
from functools import lru_cache
from time import perf_counter
from scipy.optimize import minimize
from collections import Counter
import numpy as np
from common import BASE,Guard,read,save
from cubic_bound import must
from shape import Spec,Profile,make,check
from model import Model
from transport import sweep,metric,track
from upstream import residual
from frontier import distortion
from geometry import clearance
from disk import product
from transfer_dev import rules

def proposal(B,M,C,L,mode,radius=.975):
    """Largest worst improvement (or competing utilities) in the metric ball.
    Physical quadratic uses the squared norm of the centered first variation.
    C and L encode lower bounds. No scoring data are consulted."""
    init=np.zeros(6)
    if mode=='average':weights=np.full(len(B),1/len(B))
    elif mode=='edge':weights=np.r_[np.zeros(len(B)-1),1.]
    if mode=='linear':M=np.zeros_like(M)
    def values(v):
        q=v[:5]
        a=np.einsum('ijk,k->ij',M,q)
        gain=(B-a)@q
        d=B-2*a
        target=gain-v[-1]
        tail=np.r_[C@q-L,radius*radius-q@q]
        if mode in ('average','edge'):
            target=np.r_[gain,weights@gain-v[-1]]
        return np.r_[target,tail]
    def diff(v):
        q=v[:5]
        a=np.einsum('ijk,k->ij',M,q)
        D=B-2*a
        top=np.c_[D,-np.ones(len(B))]
        if mode in ('average','edge'):
            top=np.vstack([np.c_[D,np.zeros(len(B))],np.r_[weights@D,-1.]])
        return np.vstack((top,np.c_[C,np.zeros(len(C))],np.r_[-2*q,0.]))
    e=np.r_[np.zeros(5),-1.]
    res=minimize(lambda u:-u[-1],init,jac=lambda u:e,method='SLSQP',
        constraints=[dict(type='ineq',fun=values,jac=diff)],
        options=dict(maxiter=50,ftol=1.e-10))
    z=res.x
    if not np.isfinite(z).all() or min(values(z))<-1.e-6 or z[-1]<0:
        return dict(valid=False,status=int(res.status),iterations=res.nit)
    q=z[:5]
    gain=B@q-np.einsum('k,ikj,j->i',q,M,q)
    return dict(valid=True,q=q,predicted=min(gain),utility=z[-1],status=int(res.status),iterations=res.nit)

def rows(p,T,fields,v,g,G,protect=True,margin=.035):
    R=v[:,0]
    B=-100*(g[:,0]@T)/R[:,None]
    M=(50.e6/R**2)[:,None,None]*(T.T@G@T)
    C=(1.e4/v[:,1,None])*(g[:,1]@T)
    L=np.full(len(C),margin)
    if protect:
        h=np.deg2rad(fields*p.spec.field)
        D=distortion(v,h,p.spec)
        target=max(abs(D))
        slope=1.e4*(g[1:,2]@T)/(p.spec.f*np.tan(h[1:,None]))
        length,dL=track(p)
        C=np.vstack((C,slope,-slope,-10*dL@T))
        L=np.r_[L,1.e4*(-target-D)+.002,1.e4*(D-target)+.002,.002]
    return B,M,C,L

def apply(p,T,fields,tag='a79',mode='model',protect=True,margin=.035,radius=.975,samples=None):
    if samples is None:samples=sweep(p,fields,rules()[tag])
    v,g,G,omit=samples
    B,M,C,L=rows(p,T,fields,v,omit if mode=='omit' else g,G,protect,margin)
    ans=proposal(B,M,C,L,mode,radius)
    if ans['valid']:ans['x']=p.x+T@ans['q']
    return ans

@lru_cache(maxsize=8)
def validation(nr=9,na=18,nrim=33):
    phi=np.linspace(0,np.pi,nrim)
    return np.vstack((product(nr,na),np.c_[np.sin(phi),np.cos(phi),np.zeros(nrim)],[0.,0.,0.]))

def assess(p,fields,rule,fixed=None):
    v,info=sweep(p,fields,rule,False)
    geom=clearance(p.system,info['radii'])
    if not geom['cap_ok']:raise ArithmeticError('caps')
    if fixed is None:fixed=np.array(geom['semi'])*1.01
    fixed=np.array(fixed)
    bound=clearance(p.system,fixed[[0,0,1,1,1,2,2]])
    if not bound['cap_ok'] or bound['min_gap']<.1:raise ArithmeticError('clearance')
    if min(fixed-geom['semi'])<0:raise ArithmeticError('aperture')
    h=np.deg2rad(fields*p.spec.field)
    length=sum(t.thickness for t in p.system.surfaces)
    para=p.system.paraxial()
    must(abs(para.efl/p.spec.f-1)<1.e-8 and abs(para.f_number/p.spec.fn-1)<1.e-8,'paraxial')
    return dict(rms=v[:,0],area=v[:,1],centroid=v[:,2],fixed=fixed,min_gap=bound['min_gap'],radii=geom['semi'],
                length=length,distortion=max(abs(distortion(v,h,p.spec))),info=info)

def goals(a,b,J0,J1):
    r=1-np.asarray(b['rms'])/a['rms']
    w=np.asarray(b['area'])/a['area']-1
    ttl=b['length']-a['length']
    dist=b['distortion']-a['distortion']
    ok=bool(J1<=1.001*J0 and min(w)>=0. and min(r)>=.001)
    return dict(basic=ok,strict=ok and bool(ttl<=0 and dist<=0),merit_increase=J1/J0-1,
      min_rms_gain=min(r),min_area_gain=min(w),mean_gain=1-np.mean(b['rms'])/np.mean(a['rms']),
      max_gain=1-max(b['rms'])/max(a['rms']),track_change=ttl,dist_change=dist,
      gap_change=b['min_gap']-a['min_gap'])

def run_dev():
    check()
    guard=Guard(BASE/'data/C19')
    cases=read(BASE/'data/C09/tasks.json')
    dev=[];t=perf_counter()
    plans=dict(model={},linear=dict(mode='linear'),average=dict(mode='average'),edge=dict(mode='edge'),
             omit=dict(mode='omit'),flux=dict(protect=False),fluxlinear=dict(protect=False,mode='linear'),
             fluxavg=dict(protect=False,mode='average'),small=dict(tag='j5'),product=dict(tag='r4'),
             tiny=dict(tag='a57'),wide=dict(tag='a711'))
    f=np.linspace(0,1,13)
    h=np.linspace(0,1,41)
    for i,task in enumerate(cases):
        checkpoint=BASE/f'data/C19/development/{i:03}.json'
        if checkpoint.exists():
            dev.append(read(checkpoint))
            continue
        spec=Spec(**task['spec'])
        x=np.array(task['ref']['x'])
        opt=make(**asdict(spec))
        row=dict(i=i,attempts={})
        try:
            p=Profile(x,spec,opt)
            a=assess(p,h,validation(7,14))
            J,H,T,gn=metric(x,spec)
            m=Model(spec)
            row['base']=a
            samples={}
            for name,kw in plans.items():
                try:
                    tag=kw.get('tag','a79')
                    if tag not in samples:samples[tag]=sweep(p,f,rules()[tag])
                    out=apply(p,T,f,**kw,samples=samples[tag])
                    if out['valid']:
                        x1=out['x']
                        if not max(abs(x1))<=.1:raise ArithmeticError('bounds')
                        J1=m.phi(x1)
                        if not np.isfinite(J1):raise ArithmeticError('J')
                        b=assess(Profile(x1,spec,opt),h,validation(7,14),a['fixed'])
                        out.update(goals(a,b,J,J1))
                except (ValueError,ArithmeticError,np.linalg.LinAlgError) as err:out=dict(valid=False,issue=str(err))
                row['attempts'][name]=out
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as err:row['issue']=str(err)
        save(checkpoint,row)
        dev.append(row)
        guard.tick(i+1,len(cases))
        if i%16==15:print(i+1,round(perf_counter()-t,1),flush=True)
    save(BASE/'data/C19/transfers.json',dev)
    print(Counter(x.get('issue','ok') for x in dev))
    for name in plans:
        jobs=[job['attempts'].get(name,{}) for job in dev]
        ok=[x for x in jobs if x.get('valid')]
        def count(k):return sum(x.get(k,False) for x in jobs)
        if not ok:print(name,0);continue
        print(name,count('valid'),count('basic'),count('strict'),
              *(round(100*np.median([x[k] for x in ok]),4)
                for k in ('min_rms_gain','mean_gain','max_gain','min_area_gain','merit_increase')))
if __name__=='__main__':run_dev()
