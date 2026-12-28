"""Constrained material and geometry response of one or two bonded groups.

Coordinates are power-compensated for index. L = |r|^2/8 - mu*g,
g >= 0. Exact finite changes in glass parameters are ultimately checked
on discrete prescriptions with true aimed rays. Never score this model.
"""
from s4_snell import *
from s4_lagrange import SCALES,qp,nnls
from s4_round import tangent
from model import transfer
from scipy.linalg import null_space
from scipy.optimize import lsq_linear

def chart(key,floor=.30,ct=.13,cap=None):
    cfg=json.loads(Path('models/'+key+'.json').read_text())
    pair=cfg.get('contacts')==[3,7]
    guard=cfg['gap']/.0003
    if cap is None:cap=.99978 if key in ('s4j4','s4highCap') else cfg.get('cap_limit',.9965)
    if pair:
        job,y=loadjob(key,guard,floor,cap,ct)
    else:
        job,y=setup_rear(key,False,guard,floor);job.cap_limit=cap
        y=read(key)[0]
    job.pair=pair;job.floor=floor
    x=np.r_[transfer(y[:33],G[job.I],np.full((8,3),1.65)),y[33:],coords[job.I].ravel(),alpha[job.I].ravel()]
    job.zero=int(np.argmax(abs(x[:16])))
    zero=[job.zero,6,21,31]+([14,29] if pair else [])
    job.free=np.setdiff1d(np.arange(33),zero)
    job.spec=np.stack([np.arange(35,59).reshape(8,3),np.arange(59,83).reshape(8,3)],axis=1).reshape(8,6)
    job.cols=np.r_[job.free,job.spec.ravel()]
    return job,x
def identifiers(job):
    gaps=[1,2,4,5,6]+([] if job.pair else [7])
    names=[f'center_{k+1}'for k in range(8)]+[f'gap_{i}' for i in gaps]
    names+=[f'edge_{k+1}'for k in range(8)]+[f'edgegap_{i}'for i in gaps]
    names+=[f'cap_{a}{i}'for a in '+-'for i in range(16)]
    names+=['BFL_actual','ttl']+[f'd_{a}{t}'for a in '+-'for t in (*job.fields[1:],*job.extras)]
    names+=[f'T_{t}{w}'for t in job.fields for w in 'FdC']
    if job.pair:names+=[f'{d}_{j}'for d in ('ca','cb') for j in range(14)]
    return names


def gradient(key,tag,level='8',floor='.30',ct='.13',cap=None):
    job,x=chart(key,float(floor),float(ct),None if cap is None else float(cap))
    n=int(level)
    x0=x.copy()
    t=time.monotonic()
    r,g,a=state(job,x,n,n+2,256)
    A=g.j[:,job.cols];C=r.j[:,job.cols]
    H=.25*C.T@C;grad=.25*r.v@C
    s=g.v;nf=len(job.free)
    labels=identifiers(job)
    assert len(labels)==len(s)
    ids=np.flatnonzero(s<8.e-7)
    J=A[ids,:nf];norm=np.maximum(np.linalg.norm(J,axis=1),1.e-12)
    try:nu,err=nnls((J/norm[:,None]).T,grad[:nf],maxiter=550)
    except RuntimeError:
        nu=lsq_linear((J/norm[:,None]).T,grad[:nf],method='bvls').x
        err=np.linalg.norm(grad[:nf]-nu@(J/norm[:,None]))
    mu=np.zeros(len(s));mu[ids]=nu/norm
    red=(grad-mu@A)[nf:].reshape(8,6)
    a0=alpha[job.I];slope=red[:,3:].sum(1)
    power=(red[:,3:]*a0).sum(1)
    prices={labels[i]:float(mu[i])for i in ids if mu[i]>1.e-12}
    note=dict(source=key,score=val(r),min_slack=float(s.min()),T_min=float(min(job.T.v)),raw_grad=float(np.linalg.norm(grad[:nf])),
       stationarity=float(err),prices=prices,projected_price=red.tolist(),absorption_slope=slope.tolist(),log_alpha_slope=power.tolist(),
       grid=[256,n,n+2],floor=float(floor),ct=float(ct),cap=job.cap_limit,eval_s=time.monotonic()-t)
    print(key,'score',val(r),'raw',note['raw_grad'],'residual',err,'slack',min(s),'T',note['T_min'],flush=True)
    print('top',sorted(prices.items(),key=lambda v:-v[1])[:7],flush=True)
    print('bulk',slope,'log',power,flush=True)
    np.savez('models/'+tag+'.npz',H=H,grad=grad,x=x,mu=mu,g=s,A=A,cols=job.cols,I=job.I,nf=nf,score=val(r))
    Path('runs/'+tag+'_price.json').write_text(json.dumps(note,indent=1)+'\n')

