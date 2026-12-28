"""Adiabatic material continuation with explicit attenuation and phase tangents."""
from pathlib import Path
import numpy as np
from model import G,coords,transfer,load,names,save
import json,sys,time,os
from optimize import Task
from polish import qp,loss
from optical import mtf,prescription
from moments import energy

attenuation=json.loads(Path('runs/bulk_power.json').read_bytes())['known']
alpha=np.array([attenuation.get(m,[0.,0.,0.]) for m in names])
W=np.full((8,3),1.65)
grey=names.index('MISC:Rubin-grey')
S=np.r_[np.repeat(1.,16),np.repeat(3.,15),1.,.4]
def initialize(key):
    cfg=json.loads(Path('models/'+key+'.json').read_bytes());z,I=load(key)
    x=np.r_[transfer(z,G[I],W),cfg['efl'],cfg['fno'],coords[I].ravel(),alpha[I].ravel()]
    task=Task(I,cfg['slot'],gap=.0003,margin=.00006,atten=False)
    task.full_stop=False;task.stop_clearance=.0006;task.hold_nominal=True
    task.cap_limit=.99995;task.blank_buffer=(1.00001,.00012)
    task.dlimit=.019998;task.extras=tuple(sorted(set(np.arange(.5,30.1,.5))-set(task.fields)))
    energy(task,256,6,5)
    return x,I,task

def feasible_vars(x,slot):
    return np.delete(np.arange(33),[np.argmax(abs(x[:16]))]+([31]if slot>=8 else []))

def observe(x,task,n,m):
    r,g,M=task.evaluate(x,n,m)
    assert len(r.v)>=8 and np.isfinite(r.v).all()
    return r,g,M

def walk(x,target,task,steps=60,free=None,n=4,m=5,damp=1.e-6):
    cols=feasible_vars(x,task.slot)
    scale=S[cols]
    if free:cols=np.r_[cols,free];scale=np.r_[scale,np.full(len(free),.4)]
    fixed=np.delete(np.arange(len(x)),cols)
    r,g,M=observe(x,task,n,m);feas=0.
    lm=damp;old=loss(r);frac=0.;traces=1
    move=target-x;cap=.08
    start=time.monotonic()
    for it in range(steps):
        dt=min(cap,1.-frac)
        if dt<1.e-9 and g.v.min()>=-1.e-7 and lm<1.e-9:break
        req=move[fixed]*dt
        prior_r=r.v+r.j[:,fixed]@req
        prior_g=g.v+g.j[:,fixed]@req
        jr=r.j[:,cols];jg=g.j[:,cols]
        du,eta=qp(prior_r,jr,prior_g,jg,lm,scale)
        norm=max(abs(du)/scale)
        if norm>.85 and lm<.1:
            if dt>.005:cap*=.5
            else:lm*=4.
            continue
        u=x.copy();u[cols]+=du;u[fixed]+=req
        rho=1.e-5+np.minimum(.25,.65*eta)
        proposed=np.linalg.norm(prior_r+jr@du)**2/8.+np.maximum(0.,-prior_g-jg@du)@rho
        before=old+np.maximum(0.,-g.v)@rho
        try:
            q,h,T=observe(u,task,n,m);traces+=1
            merit=loss(q)+np.maximum(0.,-h.v)@rho
        except (ArithmeticError,ValueError,AssertionError):
            merit=np.inf
        accept=merit<before if not dt else merit<max(1.4*proposed,1.5*before,.0055)
        if accept:
            x,r,g,M=u,q,h,T;frac+=dt
            old=loss(r)
            if dt>0:
                cap=min(.12,cap*1.3);lm=max(damp,.6*lm)
            else:
                lm*=.4 if before-merit>.5*(before-proposed) else 2.
                if norm<1.e-5 and g.v.min()>-1.e-7:break
        else:
            if dt>0.:cap*=.45
            if dt==0. or cap<.001:lm*=4.
        if cap<1.e-5 and frac<.99999:break
        lm=min(.1,max(lm,1.e-11))
    log=dict(frac=float(frac),steps=it+1,traces=traces,value=float(loss(r)),slack=float(g.v.min()),seconds=time.monotonic()-start)
    return x,log

def apply(x,idx,slot,tag):
    assert tag.startswith('x4')
    z=transfer(x[:33],W,G[idx])
    assert max(abs(x[35:]-np.r_[coords[idx].ravel(),alpha[idx].ravel()]))<1.e-8
    save(tag,z,idx,slot,x[33],x[34])
    d=mtf(prescription(z,idx,slot,x[33],x[34]),96)
    return dict(score96=d['score'][0],min_transmission=float(np.min(d['absorption_only_transmission'])),minL=d['min_travel'])

def single(spec):
    key,pattern,tag=spec.split(',')
    x,I,task=initialize(key)
    target=x.copy();idx=I.copy()
    idx[[int(v)-1 for v in pattern]]=grey
    target[35:]=np.r_[coords[idx].ravel(),alpha[idx].ravel()]
    u,log=walk(x,target,task)
    log.update(key=key,pattern=pattern,tags=tag,ids=[names[i]for i in idx])
    if log['frac']>.99999999:
        try:log.update(apply(u,idx,task.slot,tag))
        except ValueError:log['invalid']=True
    Path('runs/'+tag+'_path.json').write_text(json.dumps(log,indent=2)+'\n')
    print(tag,log,flush=True)
if __name__=='__main__':
    os.environ['WIDE_DISCRETE']='0'
    for spec in sys.argv[1:]:single(spec)
