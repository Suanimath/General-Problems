"""Run the long branch of the absorption homotopy and inspect active multipliers."""
from x4path import *
from scipy.optimize import nnls
from shadow import labels
from polish import run

def kkt(x,j,p,q):
    r,g,M=j.evaluate(x,p,q)
    free=feasible_vars(x,j.slot)
    active=np.flatnonzero(g.v<1.e-6);C=g.j[active]
    gr=.25*r.v@r.j
    if len(active):
        z=np.linalg.norm(C[:,free],axis=1)
        lam,_=nnls((C[:,free]/z[:,None]).T,gr[free])
        lam/=z
    else:lam=np.zeros(0)
    delta=gr-lam@C
    return dict(value=loss(r),slack=g.v.min(),multipliers={labels(j)[k]:l for k,l in zip(active,lam)},residual=float(np.linalg.norm(delta[free])),slope=delta[35:].tolist())

def refine(x,idx,task,tag,steps=None):
    assert tag.startswith('x4')
    y=np.r_[transfer(x[:33],W,G[idx]),x[33:35]]
    task.I=idx;task.absorb[:,::2]=alpha[idx].T
    task.extras=tuple(sorted(set(np.arange(.125,30.1,.125))-set(task.fields)))
    energy(task,256,12,9)
    steps=steps or [(5,6,58),(7,8,39),(8,10,25)]
    for n,m,it in steps:
        y=run(task,y,n,m,it,23.52,3.80,0)
    x=np.r_[transfer(y[:33],G[idx],W),y[33:],coords[idx].ravel(),alpha[idx].ravel()]
    log=kkt(x,task,n,m)
    v=loss(task.evaluate(y,n,m)[0])
    assert abs(log['value']-v)<1.e-10
    save(tag,y[:33],idx,task.slot,*y[33:],predicted=v,margin=log['slack'],gap=task.gap)
    s=mtf(prescription(y[:33],idx,task.slot,*y[33:]),256)
    log.update(score256=s['score'][0],transmission=float(np.min(s['absorption_only_transmission'])),minL=s['min_travel'],fields=s['mtf'])
    return log

def track(spec):
    key,pattern,tag=spec.split(',')
    assert tag.startswith('x4')
    x,I,t=initialize(key);target=x.copy();idx=I.copy()
    idx[[int(k)-1 for k in pattern]]=grey
    target[35:]=np.r_[coords[idx].ravel(),alpha[idx].ravel()]
    y,log=walk(x,target,t,steps=183,n=4,m=5,damp=2.e-6)
    log.update(key=key,pattern=pattern,idx=[names[k] for k in idx])
    np.savez('models/'+tag+'_transition.npz',x=y,I=idx)
    print('move',tag,log,flush=True)
    if log['frac']>.99999999:
        try:log.update(refine(y,idx,t,tag))
        except (ArithmeticError,ValueError)as e:log['failure']=str(e)
    Path('runs/'+tag+'_track.json').write_text(json.dumps(log,indent=2)+'\n')
    print('done',tag,log.get('score256'),log.get('slack'),flush=True)
if __name__=='__main__':
    os.environ['WIDE_DISCRETE']='0'
    for spec in sys.argv[1:]:track(spec)
