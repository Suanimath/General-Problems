"""Constrained optical continuation. Track local material interventions in
a geometry chart using the KKT equations of a changing quadratic surrogate.
The proxy here is a pupil-averaged ray residual plus physical bandwidth.
It is used only to find the basin, never to assign the MTF score.
"""
from x4track import *
from x4forced import constraints
from optimize import grid,cat,wl
import optimize
from contextlib import contextmanager
from shadow import labels
from collections import Counter

def spot(a,slot,idx,atten,pr,fields,n,m,freq=20.,energy_weights=None):
    weights=energy_weights
    pos=pr[:,:,5:,:2];centroid=(pos*weights[:,None]).sum(2).sum(1)/3.
    r=(pos-centroid[:,None,None,:])*np.sqrt(weights[:,None]/12.)/.01611
    mt=pr[:,:,2,3]-pr[:,:,1,3];ms=pr[:,:,4,2]-pr[:,:,3,2]
    signs=np.array([0.,1.]);width=mt[:,:,None]*(1.-signs)+ms[:,:,None]*signs
    bw=(20.*4./np.pi*wl[:,None]/width).sum(1)/3.
    return cat([r,bw]),1.-bw

@contextmanager
def geometric(task,k=1):
    keep=(task.nodes,task.energy_weights,optimize.otf,task.extras)
    task.nodes=np.vstack((task.nodes[:5],grid(k)[1:-3,:2]));task.energy_weights=grid(k)[1:-3,2]
    optimize.otf=spot
    task.extras=tuple(sorted(set(np.arange(1.,30.1,1.))-set(task.fields)))
    try:yield
    finally:task.nodes,task.energy_weights,optimize.otf,task.extras=keep

def arc(x,target,task,N=108,nominal=.1,reg=3.e-6):
    cols=feasible_vars(x,task.slot);scale=S[cols]
    dr=target-x;tc=x.copy()
    r,g,_=observe(x,task,1,1)
    cost=loss(r);frac=0.;traces=1;lm=reg;h=nominal
    start=time.monotonic()
    weighted=0.;tangent=0.;dual=0.
    rejected=Counter()
    for step in range(N):
        span=min(h,1.-frac)
        err=min(1.,span/.04)
        v=dr*span
        J=r.j[:,cols];C=g.j[:,cols]
        base=r.v+r.j@v
        G0=g.v+g.j@v
        safety=np.zeros(len(G0));safety[30:62]=.001*err
        move,d=qp(base,J,G0-safety,C,lm,scale)
        norm=max(abs(move)/scale)
        v[cols]=move
        pred=base+J@move
        rho=1.e-5+np.minimum(.2,.55*d)
        expected=pred@pred/8.+np.maximum(0.,-G0-C@move)@rho
        initial=cost+np.maximum(0.,-g.v)@rho
        flag=''
        if norm>.85:flag='trust'
        else:
            try:
                y=x+v
                if span:y[35:]=tc[35:]+(frac+span)*dr[35:]
                q,p,_=observe(y,task,1,1);traces+=1
                current=loss(q)+np.maximum(0.,-p.v)@rho
                # Restore the active contact geometry by a separate Newton projection.
                if span>0 and (current>expected+.00005 or p.v.min()<-2.e-4):
                    corr,mu=qp(q.v-pred,q.j[:,cols],p.v-safety,p.j[:,cols],max(lm*.1,1.e-7),scale)
                    if max(abs(corr)/scale)<max(norm,.12):
                        z=y.copy();z[cols]+=corr
                        try:
                            q1,p1,_=observe(z,task,1,1);traces+=1
                            candidate=loss(q1)+np.maximum(0.,-p1.v)@rho
                            if candidate<current or (p1.v.min()>-1.e-5 and p.v.min()<-1.e-4 and candidate<current*1.01):
                                q,p,y,current=q1,p1,z,candidate
                        except (ArithmeticError,ValueError,AssertionError):pass
                if not np.isfinite(current):flag='nan'
                if span==0 and current>=initial:flag='opt'
                if span>0 and current>max(.0052,.00017+expected+.25*max(initial-expected,0.)):flag='curve'
                if span>0 and current>.007 and current>max(initial+.00005,expected+.000025):flag='poor'
                if p.v.min()<-max(.04,-g.v.min()*.65):flag='slack'
            except (ArithmeticError,ValueError,AssertionError):flag='travel'
        if flag:
            rejected[flag]+=1
            if not span:
                lm=min(.2,lm*5.)
                if norm<2.e-5 or lm>=.2:break
            elif h>.001 and (norm>.55 or flag in ('curve','slack','poor','travel')):
                h*=.48
            else:
                lm*=5.
                if lm>.08:break
            continue
        lam=d/4.
        weighted+=float(lam@(g.j@dr))*span
        tangent+=float((r.v@(r.j@dr)*.25-lam@(g.j@dr))*span)
        dual=max(max(lam),dual)
        x,r,g=y,q,p
        cost=loss(r)
        frac=min(1.,frac+span)
        if span:
            if current<expected+.00005:h=min(nominal,h*1.43)
            else:h=max(.0008,h*.95)
            lm=np.clip(.72*lm,.3*reg,.1)
        else:
            lm=np.clip((.5 if initial-current>.25*(initial-expected)else 2.)*lm,1.e-10,.01)
            if norm<3.e-6 and g.v.min()>-1.e-7:break
    info=dict(fraction=frac,traces=traces,attempts=step+1,seconds=time.monotonic()-start,
         slack=float(g.v.min()),score_proxy=float(cost),rejected=dict(rejected),
         largest_dual=float(dual),constraint_term=weighted,predicted_tangent=tangent,
         limits=[(labels(task)[k],g.v[k])for k in np.argsort(g.v)[:3]])
    return x,info

def select(spec):
    src,t=spec.split(':')
    if len(src)==1:
        menu=json.load(open('runs/x4fam'+src+'_menu.json'))
        row=menu[int(t)]
        key=row['source'];I=np.array(row['index'],int)
    else:
        key=src;I=load(key)[1].copy()
        for j,s in constraints(t).items():I[j]=s
    return key,I

def chart(spec,tag,variant='normal'):
    assert tag.startswith('x4')
    key,idx=select(spec)
    x,I,task=initialize(key)
    target=x.copy();target[35:]=np.r_[coords[idx].ravel(),alpha[idx].ravel()]
    target[33:35]=x[33:35]
    with geometric(task,1 if variant!='dense' else 2):
        v,info=arc(x,target,task,N=104,nominal=.145,reg=3.e-6)
    info.update(key=key,spec=spec,tag=tag,ids=[names[i]for i in idx])
    if info['fraction']>.999999:
        try:
            z=transfer(v[:33],W,G[idx])
            assert np.max(abs(v[35:]-target[35:]))<1.e-8
            save(tag,z,idx,task.slot,*v[33:35])
            nominal=prescription(z,idx,task.slot,*v[33:35],False)
            nominal[0][np.flatnonzero(nominal[0][:,3]!=1.),5:]=alpha[idx]
            d=mtf(nominal,96)
            info.update(score96=d['score'][0],minL=d['min_travel'])
        except (ValueError,ArithmeticError)as ex:info['failure']=str(ex)
    print(tag,spec,'progress',round(info['fraction'],5),'proxy',round(info['score_proxy'],8),
        'slack',round(info['slack'],6),'score96',info.get('score96'),info['attempts'],'time',round(info['seconds'],1),flush=True)
    Path('runs/'+tag+'_trail.json').write_text(json.dumps(info,indent=1)+'\n')
    return info

def test(tag,specs,variant='normal'):
    for i,spec in enumerate(specs):
        code=tag+str(i)
        if Path('runs/'+code+'_trail.json').exists():continue
        try:chart(spec,code,variant)
        except (ValueError,ArithmeticError,AssertionError)as exc:print('failed',code,type(exc),str(exc)[:100],flush=True)
if __name__=='__main__':
    os.environ['WIDE_DISCRETE']='0';test(sys.argv[1],sys.argv[2:])
