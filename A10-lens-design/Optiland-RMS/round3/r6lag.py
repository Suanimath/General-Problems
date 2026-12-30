"""Six-objective positions, common-power chart. All numerical work is on CUDA.
This is a paired comparison of local Gauss-Newton and Lagrangian predictions.
Uses r6gpu_search for the subsequent active-set solve with unrestricted switches.
"""
import argparse
import time
from pathlib import Path
import json
from o6host import cp, pulse, ident
from r6gpu_search import (Batch, catalog, empty, kernel, labels, down, read, launch,
                          check, exported, budget, module)
RC=42
RA=5
RK=28
RM=18
RD=41

def batch42(opt,z,p):
    b=len(z)
    n=len(p)
    m=30*n+12
    states=empty(b,RC,47)
    bad=cp.zeros(b,cp.int32)
    peaks=cp.empty((b,12),cp.int32)
    radii=empty(b,12,15*n)
    A=empty(b,40,RC)
    # The analytic adjoint writes only the current colour's material columns.
    Y=cp.zeros((b,45,m),cp.float64)
    X=empty(b,RC,m)
    W=empty(b,RC,30*n)
    launch(opt,'geometry',b*RC,(z,b,RC,5,states,bad))
    kernel(opt,'lagmedium',b,(states,),threads=32)
    ray=(states,p,b,RC,n,11,8)
    launch(opt,'rays',b*15*n,(*ray,0,Y,radii,peaks,bad,z))
    kernel(opt,'peaks',b*12,(radii,n,bad,peaks))
    launch(opt,'rays',b*12,(*ray,1,Y,radii,peaks,bad,z))
    launch(opt,'chainR6',b*RC*m,(Y,states,b,RC,n,bad,peaks,radii,X))
    launch(opt,'lagdn',b*RM*m,(Y,b,n,X))
    kernel(opt,'residual',b*RC*5,(X,p,RC,n,bad,W))
    launch(opt,'inequalities',b*RC*40,(X,states,b,RC,n,bad,0.,A))
    return W,A,bad

def hessian(opt,start,p,h):
    b=2*RD+1
    z=empty(b,64)
    kernel(opt,'lagseed',b,(start,z,h),threads=64)
    A=empty(b,40,RC)
    G=empty(b,RC)
    gn=empty(RC,RC)
    bad=cp.zeros(b,cp.int32)
    for k in range(0,b,9):
        rows=z[k:k+9]
        W,a,failed=batch42(opt,rows,p)
        A[k:k+9]=a
        bad[k:k+9]=failed
        # Keep the anchor normal matrix. Only first row of later blocks is also fully reduced.
        m=gn if not k else empty(RC,RC)
        opt.get_function('lagdot')((RC*RC,len(rows)),(128,),(W,len(p),G[k:],m))
        pulse()
    if cp.any(bad).item():raise RuntimeError('Untraceable perturbed state')
    mu=empty(RA)
    diag=empty(11)
    kernel(opt,'lagmu',1,(G,A,mu,diag),threads=1)
    H=empty(RD,RD)
    kernel(opt,'laghess',RD,(G,A,mu,h,H),threads=64)
    pulse(force=True)
    return H,gn,G,A,mu,diag

def candidates(opt,anchor,g,use,args):
    b=Batch(opt,5,1,(7,14,48),1.e4,0.)
    coarse=hessian(opt,anchor,b.p,args.h)[0]
    fine,gn,G,A,mu,diag=hessian(opt,anchor,b.p,args.half)
    models=empty(2,RD,RD)
    sens=empty(2,RK,RM)
    red=empty(2,RM,RM)
    grad=empty(RM)
    kernel(opt,'lagmodel',1,(coarse,fine,gn,models,diag))
    kernel(opt,'lagkkt',2,(models,A,args.ridge,sens,diag))
    kernel(opt,'lagred',2,(models,A,G,mu,sens,red,grad,diag))
    pulse()
    print('KKT',down(diag),down(mu),flush=True)
    n=len(g)
    record=empty(2,21,n,2,2)
    counts=cp.zeros((2,21,2),cp.uint64)
    opt.get_function('lagscreen')((n,21,2),(128,),
                (anchor,g,use,n,red,grad,sens,mu,args.trust,args.penalty,record,counts))
    pulse(force=True)
    states=empty(2*21*args.top,64)
    details=empty(2*21*args.top,10)
    opt.get_function('lagpick')((21,2),(128,),
                (anchor,g,n,record,grad,sens,red,mu,A,states,details,args.top,args.fraction))
    pulse()
    return states,dict(grid=[7,14,48],diag=down(diag),mu=down(mu),calls=budget(opt),
         diag_keys=['anchor','max_stationarity','h_difference','raw_h_norm','skew_norm',
                    'GN_top_res','GN_bottom_res','GN_red_skew','L_top_res','L_bottom_res','L_red_skew'],
         reduced_gradient=down(grad),reduced_hessian=down(red),sensitivity=down(sens),
         contacts=down(A[0]),eligibility=down(counts),proposals=down(details),
         proposal_keys=['regularized_delta','linear','quadratic','min_linear_mu','min_linear_slack','maxstep',
                        'element_a','element_b','glass_a','glass_b'])

def save(out,data):
    target=Path(out)
    f=target.with_suffix('.part')
    f.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n')
    f.replace(target)

def run(args,planner=candidates,models=('GN','Lagrange')):
    t0=time.monotonic()
    data=dict(params=vars(args),device=ident(),rows=list(models),source='models/f4n5.report.json')
    print('R6 Lagrange',data,flush=True)
    audit=module('r6gpu_audit.cu')
    code='#define R6_METER 1\n'+'\n'.join(Path(f).read_text() for f in
                                    ('r6gpu_rays.cu','r6gpu_opt.cu','r6lag.cu'))
    opt=cp.RawModule(code=code,backend='nvrtc',options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    report=read(data['source'])
    s,stop=exported(report,audit)
    g,pick,near,cat=catalog(opt)
    m=len(g)
    legal=cp.zeros(m,cp.int32)
    use=cp.zeros_like(legal)
    total=cp.zeros(1,cp.int32)
    ids=labels(read('models/f4n5.json')['ids'])
    names=labels(cat['order'])
    excluded=read('excluded.json')
    banned=labels(excluded)
    launch(opt,'legal',m,(names,banned,ids,m,len(excluded),legal,pick))
    launch(opt,'spectra',m,(g,legal,m,use,total))
    base=empty(1,64)
    launch(opt,'seed',1,(s,g,pick,near,1,0,72493,base,stop,0.))
    pulse()
    z,model=planner(opt,base,g,use,args)
    data.update(variation=model,initial=down(z),catalog=cat,seconds_to_screen=time.monotonic()-t0)
    save(args.out,data)
    if args.dry:return
    radau=getattr(args,'radau',False)
    coarse_rule=tuple(getattr(args,'rule',(4,5,14))) if radau else (3,6,16)
    rough=Batch(opt,stop,len(z),coarse_rule,1.e3,3.e-6)
    if radau:
        from r6radau import FLAGS
        nr,na,rim=coarse_rule
        if rough.N!=36 or min(na,nr,rim)<2 or nr>11:raise ValueError('36-ray pupil quota')
        aux=cp.RawModule(code=Path('r6radau.cu').read_text(),options=FLAGS)
        launch(aux,'rings6',rough.N,(nr,na,rim,rough.p))
        diag=empty(4);fail=cp.zeros(1,cp.int32)
        kernel(aux,'rule6',1,(rough.p,rough.N,2*nr,2*min(na,rim)-1,diag,fail),threads=1)
        if fail.get().item():raise ValueError('radau moments')
        data['radau_moments']=down(diag)
    history,score=rough.optimize(z,args.steps,3,2.)
    if radau:
        data['radau_proxy']=down(score)
        validation=Batch(opt,stop,len(z),(7,14,48),1.e4,7.e-7)
        _,_,_,score=validation.evaluate(z)
    top,stats=rough.shortlist(z,score,args.keep)
    data['coarse']=dict(scores=down(score),states=down(z),stats=stats,trace_budget=budget(opt))
    print('after coarse',stats,flush=True)
    save(args.out,data)
    fine=Batch(opt,stop,len(top),(6,12,32),1.e5,5.e-7)
    history,score=fine.optimize(top,args.polish,3,.65)
    final,stats=fine.shortlist(top,score,args.keep)
    data['fine']=dict(scores=down(score),states=down(top),stats=stats,trace_budget=budget(opt))
    print('after polish',stats,flush=True)
    physical=Batch(opt,stop,len(final),(12,24,128),1.e6,2.e-7)
    lens,val=physical.physical(final)
    results=[]
    data.update(geometry=down(lens),values=down(val),chosen=down(final),audit=results)
    for j in range(len(final)):
        f=lens[j]
        launch(audit,'setup',1,(f,f,0.,stop,f,1),1)
        checks=[]
        for grid in ((16,64,0.,256,.999999,15),(32,128,.351,1440,1.,15)):
            u=check(audit,f,stop,report['score'],*grid)
            checks.append(u)
            print('retrace',j,grid[0],u['score'],u['cuda_checks_passed'],flush=True)
        results.append(checks)
    data['wall_seconds']=time.monotonic()-t0
    save(args.out,data)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--top',type=int,default=2)
    p.add_argument('--keep',type=int,default=3)
    p.add_argument('--steps',type=int,default=28)
    p.add_argument('--polish',type=int,default=38)
    p.add_argument('--trust',type=float,default=.8)
    p.add_argument('--penalty',type=float,default=.002)
    p.add_argument('--ridge',type=float,default=1.e-8)
    p.add_argument('--fraction',type=float,default=1.)
    p.add_argument('--dry',action='store_true')
    run(p.parse_args(namespace=argparse.Namespace(h=1.e-5,half=5.e-6)))
