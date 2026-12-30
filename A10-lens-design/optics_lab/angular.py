"""Conserve all sixteen measured contrasts and the throughput minimum.

Per-axis adjoints reuse the W6 FP64 wave propagation. No general BLAS.
Only the untouched independent disk scorer confirms a physical candidate.
"""
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace

from .wide_search import (W, CONTACT, REF, PROFILES, Guided, lens_bytes, review,
                          w6audit, NV, NZ, unpack, get)
from .optics import cp, pulse, require, dump

BASE=Path(__file__).resolve().parent/'results'/'j3030'


def derivatives(e,n):
    s=e.centre
    r,_=e.sampled(s)
    E=cp.empty((12,n*n//2,2))
    rows=cp.empty((12,n,10));T=cp.empty((12,10))
    adj=cp.empty((12,14));f=cp.empty(9);bad=cp.zeros(1,cp.int32)
    e.K('pupil6',(n*n//256,12),128,s,r,n,E,bad)
    e.K('autocorr6',(n,12),n,r,n,E,rows,bad)
    e.K('sum6',(12,),n,rows,n,T)
    e.K('back6',(1,),1,T,r,n,adj,f,bad)
    pulse()
    pix=cp.empty_like(E)
    J=cp.empty((9,NZ))
    # Each field has its own common d-line chief. Thus one reverse pass
    # per orientation returns four independent MTF covectors.
    for j in (0,1):
        e.K('xAxis',(1,),1,T,r,n,adj,j,bad)
        e.K('pixel6',(n*n//256,12),128,adj,n,r,E,pix)
        _,per,_=e.reverse(s,n,r,pix,adj,bad)
        J[j:8:2]=per[:,:NZ].reshape(4,3,NZ).sum(axis=1)
    # The bottleneck is the d-line at 30 degrees in all archived controls.
    count=2.*(E[10,:,0]>0.).sum()
    intensity=T[:,0]/count
    require((bad[0]==0)&(cp.argmin(intensity)==10)&(count>0.),'failed or switched pupil')
    pix.fill(0.)
    pix[10,:,0]=4.*E[10,:,0]**2/count
    total,_,_=e.reverse(s,n,r,pix,adj,bad,component=1)
    J[8]=total[:NZ]
    require((bad[0]==0)&cp.isfinite(J).all(),'failed per-axis reverse')
    return cp.concatenate((f[1:],intensity[10:11])),J


def _channel(report):
    return cp.asarray([report['mtf_TS']+[report['min_mean_bulk_intensity']]],cp.float64).ravel()


def _target(report):
    return cp.concatenate([_channel(report[key]) for key in ('grid256','grid512')])


def _solve(e,J,current,wanted,d,a):
    H,A=e.H.copy(),e.A.copy()
    m=len(J)
    H[:NZ,NZ:NZ+m]=-J.T
    A[:,NZ:]=0.
    response=e.solve(H,A,a.shift)[:,:m].T.copy()
    tangent=response[:,:NZ]
    G=(J[:,None,:]*tangent[None,:,:]).sum(2)
    anti=cp.abs(G-G.T).max()
    require((cp.diag(G)>1.e-19)&(anti<1.e-8*(1.+cp.abs(G).max())), 'invalid tangent Gram')
    G=cp.ascontiguousarray(.5*(G+G.T))
    C=e.A[e.which,:NZ]
    eq=(C[None,:,:]*tangent[:,None,:]).sum(2)
    station=((e.H[:NZ,:NZ][None,:,:]*tangent[:,None,:]).sum(2)+a.shift*tangent
             -(C.T[None,:,:]*response[:,None,NZ:]).sum(2)-J)
    require((cp.abs(eq).max()<1.e-8)&(cp.abs(station).max()<1.e-7),'tangent KKT residual')
    init=current+(d[:,None,:]*J[None,:,:]).sum(2)
    rhs=cp.ascontiguousarray(wanted-init)
    z=cp.empty_like(rhs)
    diagnostics=cp.empty((len(d),3))
    e.K('xProject',(len(d),),1,G,rhs,m,12288,z,diagnostics)
    corrected=d+(z[:,:,None]*tangent[None,:,:]).sum(1)
    pred=current+(corrected[:,None,:]*J[None,:,:]).sum(2)
    require(cp.isfinite(pred)&cp.isfinite(z)&(z>=0.),'invalid projection')
    pulse()
    return corrected,dict(initial=dump(init),predicted=dump(pred),target=dump(wanted),
            multipliers=dump(z),dual_iterations_violation_complementarity=dump(diagnostics),
            gram_asymmetry=dump(anti),eq_error=dump(cp.abs(eq).max()),
            stationarity=dump(cp.abs(station).max()))


def _measure(e,s):
    val=cp.empty((2,9));channels=cp.empty((2,9))
    for k,n in enumerate((256,512)):
        r,_=e.sampled(s)
        E=cp.empty((12,n*n//2,2))
        rows=cp.empty((12,n,10));T=cp.empty((12,10))
        adj=cp.empty((12,14));bad=cp.zeros(1,cp.int32)
        e.K('pupil6',(n*n//256,12),128,s,r,n,E,bad)
        e.K('autocorr6',(n,12),n,r,n,E,rows,bad)
        e.K('sum6',(12,),n,rows,n,T)
        e.K('back6',(1,),1,T,r,n,adj,val[k],bad)
        count=2.*(E[10,:,0]>0.).sum()
        require((count>0.)&(bad[0]==0)&cp.isfinite(val[k]).all(),'failed dense pupil')
        channels[k,:8]=val[k,1:]
        channels[k,8]=T[:,0].min()/count
        pulse()
    return channels.ravel(),val


def experiment(cmd,src,save):
    profile={'angular1':'axis','angular2':'room','angular3':'stable'}[cmd]
    if profile=='axis':
        PROFILES[profile]=dict(PROFILES['contact'],cap='.999999')
    elif profile=='room':
        PROFILES[profile]=dict(PROFILES['contact'],floors=PROFILES['reference']['floors'])
    else:
        PROFILES[profile]=dict(PROFILES['reference'],cap='.999997')
    base=src.read(BASE/'anchor.disk.json')
    if src.digest(REF)!=base['lens_sha256']:raise ValueError('base changed')
    fixed=src.read(BASE/'contact.disk.json')
    seed=src.read(BASE/'contact.state.json')
    e=Guided(src.read(CONTACT),seed,profile,extra=('../optics_lab/axis.cuh',))
    a=SimpleNamespace(radius=.003,weights=[1.,.95],fractions=[1.],shift=0.,
                      reserve=3.e-10,fix=5,fd=4.e-6)
    values,grad,_=e.at(e.centre,True)
    d,kkt=e.solve2(grad,a)
    channels,deriv=zip(*(derivatives(e,n) for n in (256,512)))
    current=cp.concatenate(channels);J=cp.concatenate(deriv)
    summed=((current.reshape(2,9)[:,:8,None]-1.)*.25*J.reshape(2,9,NZ)[:,:8,:]).sum(1)
    err=cp.abs(summed-grad).max()
    require(err<5.e-9,'per-axis recombination mismatch')
    match=_target(base)
    score0=cp.asarray([base[k]['score'] for k in ('grid256','grid512')],cp.float64)
    score1=cp.asarray([fixed[k]['score'] for k in ('grid256','grid512')],cp.float64)
    eps=cp.asarray([2.e-9,2.e-8,5.e-8],cp.float64)
    desired=match[None,:]+eps[:,None]
    corrected,receipt=_solve(e,J,current,desired,d,a)
    save('axes',dict(channel_order='grid 256 then 512, 0T 0S 10T 10S 20T 20S 30T 30S Tmin',
         reference=dump(match),start=dump(current),reference_scores=dump(score0),
         objective_gradient_test=dump(err),controls=e.params,jacobian=dump(J),kkt=kkt,step=receipt))
    # A trial on the unmodified total gradient and its matched projection
    # receive identical nonlinear restoration and full integration budgets.
    allmoves=cp.concatenate((d,corrected))
    tests,step,c,q,walk=e.path(a,allmoves)
    valid=(q[:,12]>0.)&(q[:,11]==0.)&(c.min(1)>-1.e-10)
    X=cp.empty((len(tests),18));scores=cp.empty((len(tests),2,9))
    for i in range(len(tests)):
        X[i],scores[i]=_measure(e,tests[i:i+1])
    improve=X-match
    acceptable=valid&(improve>5.e-11).all(1)&(scores[:,:,0]<score0-1.e-12).all(1)
    against=scores[:,:,0]-score1
    sel=cp.argmin(cp.where(acceptable,scores[:,0,0],cp.inf))
    win=int(sel.item()) if cp.any(acceptable).item() else None
    stats=dict(profile=PROFILES[profile],steps=dump(step),restore=walk['restore'],
          min_slack=dump(c.min(1)),scores=dump(scores[:,:,0]),channel_improvement=dump(improve),
          difference_to_contact=dump(against),valid=dump(valid),accepted=dump(acceptable),winner=win)
    save('axis_trials',stats)
    print('MTF and throughput',stats['scores'],dump(improve.min(1)),win,flush=True)
    if win is None:return dict(no_common_descent=True)
    best=dict(unpack(get(tests[win])),glass=e.glass,profile=profile,physical_stop=True,
             stop_surface=5,air34=False,direct=dump(scores[win]))
    save(profile+'.state',best)
    engine=w6audit.Engine(fft_check=True)
    path=Path('models')/('w6lab_'+profile+'.optiland.json')
    with chdir(W):payload=lens_bytes(best,'w6lab_'+profile,engine)
    with path.open('xb') as file:file.write(payload)
    out=review(src,path,engine,profile,save,base)
    item=src.read('runs/'+profile+'.disk.json')
    if not out.get('better_both'):return out
    actual=_target(item)
    require((cp.abs(actual-X[win])<1.e-10)&(actual>match+5.e-11),'independent channel regression')
    precise=cp.asarray([item[g]['score'] for g in ('grid256','grid512')],cp.float64)
    out.update(all_improvements=dump(actual-match),direct=dump(precise),
        percent_improvement=dump((score0-precise)*100./score0),difference_to_contact=dump(precise-score1),
        required_percent_drop=dump((precise-.0028)*100./precise))
    save(profile+'.confirmed',out)
    return out
