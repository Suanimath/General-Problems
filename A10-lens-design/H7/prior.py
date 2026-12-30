"""CUDA-only glass proposal lists. Torch and CuPy workers run sequentially.
This is not the competition scorer. Learned features never replace glass data.
"""
import ast,fcntl,json,os,signal,sys,time,traceback
from pathlib import Path

BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
W=ROOT/'Optiland-WideAngle'
R=ROOT/'Optiland-RMS'/'round3'
D=ROOT/'Optiland-Doublet'
ANCHORS=['d5_bestApex','d5_bphUpper','d5_bestSixAll','d5_bestStrip']
def read(path):
    return json.loads(path.read_bytes())
def wide_virtual(key):
    direct=W/'runs'/('w5_'+key+'.json')
    if direct.is_file():return read(direct)
    for suffix in ('','2','3'):
        d=read(W/'runs'/('w5_pressure'+suffix+'.json'))
        if key in d:return d[key].get('S',d[key].get('state'))
    raise KeyError(key)
def inputs(task):
    path={'w':W,'r':R,'d':D}[task]
    G=read(path/'glass.json')
    excluded=read(path/'excluded.json')
    if task=='w':
        bulk=read(W/'runs/bulk_power.json')['known']
        G={k:v for k,v in G.items() if k in bulk and k not in excluded}
        base=read(W/'runs/w6blank2.best.json')
        q=[base]+[wide_virtual(key) for key in ('zP1','Ch8','vH7')]
        return G,[],[p['ns'] for p in q],[base['glass']], [bulk[k] for k in G], [p['al'] for p in q]
    if task=='r':
        G.update(read(R/'runs/q4_catalog.json')['new'])
        models=[read(R/'models/f4n5.json')]
    else:
        extra=read(D/'runs/r2_qualify.json')['frozen_n_and_k']
        for k,v in extra.items():G.setdefault(k,v)
        excluded=[k for k in excluded if k not in extra]
        models=[read(D/'models'/(name+'.json')) for name in ANCHORS]
    ids=[p['ids'] for p in models]
    return G,excluded,[[G[k] for k in row] for row in ids],ids,None,None

def start():
    global torch,worker,mark,duty
    if os.getenv('DEVICE_RMS')!='gpu' or not all(os.getenv(k) for k in ('GPUQ_JOB_ID','GPUQ_VRAM_MIB','GPUQ_CPUS')):
        raise RuntimeError('Use the guarded GPUQ launcher')
    worker=open('/tmp/optiland-o6-worker-'+str(os.getuid())+'.lock','a')
    fcntl.flock(worker,fcntl.LOCK_EX)
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.cuda.set_device(0)
    torch.set_default_device('cuda:0')
    torch.cuda.set_per_process_memory_fraction(.025,0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    duty=float(os.environ['RMS_DUTY'])
    if not .01<=duty<=.08:raise ValueError('duty')
    def reset(*unused):
        global mark
        mark=None
    signal.signal(signal.SIGCONT,reset)
    mark=None
    pulse()

def pulse():
    global mark
    e=torch.cuda.Event(enable_timing=True,blocking=True)
    e.record();e.synchronize()
    if mark is not None:
        time.sleep(min(.25,mark.elapsed_time(e)*.001)*(1./duty-1.))
    mark=torch.cuda.Event(enable_timing=True);mark.record()

def out(x):
    if not x.is_cuda:raise RuntimeError('unexpected host tensor')
    return x.detach().tolist()
def tensor(v):
    return torch.tensor(v,device='cuda:0',dtype=torch.float64)
def valid(x,msg):
    if not x.is_cuda or not x.all().item():raise ValueError(msg)

def load_flow():
    sys.path.insert(0,str(BASE/'vendor'/'AbbeFlow'))
    from abbeflow.version import COEFF_CONVENTION
    from abbeflow.flow import NeuralSplineFlow
    from abbeflow.lift import nd_vd_to_coeffs
    checkpoint=BASE/'vendor/AbbeFlow/abbeflow/pretrained/abbeflow_v1.pt'
    package=torch.load(checkpoint,map_location='cuda:0',weights_only=True)
    if package['coeff_convention']!=COEFF_CONVENTION:raise ValueError('Buchdahl convention')
    flow=NeuralSplineFlow(**package['flow_config'])
    flow.load_state_dict(package['flow_state_dict'],strict=True)
    if not all(v.is_cuda for v in flow.state_dict().values()):raise ValueError('flow placement')
    flow.eval()
    print('AbbeFlow',package['flow_config'],flush=True)
    # Use the author's lift in its native precision. Never replace measured F/d/C by it.
    return flow,nd_vd_to_coeffs

def encode(flow,lift,nv):
    flow.float()
    c=lift(*nv.float().unbind(-1))
    if not c.is_cuda:raise RuntimeError('Buchdahl tensor placement')
    z0=flow.encode(c)
    pulse()
    # Promote learned weights for the proposal metric and round-trip verification.
    f=flow.double()
    u=c.double()
    z=f._to_std(u)
    logdet=(-f.data_std.log().sum()).expand(len(u))
    for layer in f.layers:
        z,logdet=layer(z,logdet)
    lp=logdet-.5*(z.square()+tensor(6.283185307179586).log()).sum(-1)
    pulse()
    err=(f.decode(z)-u).abs().amax(dim=1)
    valid(torch.isfinite(lp)&torch.isfinite(err),'flow finite')
    valid(err<1.e-6,'flow inverse')
    metrics=dict(native32_vs_promoted64_max=out((z-z0.double()).abs().amax()),
                 inverse_error=out(err.max()),log_density_range=out(torch.stack([lp.min(),lp.max()])))
    f.float()
    pulse()
    return z,lp,metrics

def happy(nv,count):
    # Fit the same Box-Cox likelihood in log coordinates. SciPy never runs.
    logs=nv[:count].log()
    logs=logs-logs.mean(0)
    # Centering removes the lambda-dependent Jacobian term exactly. The
    # objective is now -log std(y), y=expm1(lambda*logs)/lambda. Solve
    # cov(y,dy/dlambda)=0 instead of comparing nearly equal likelihoods.
    def slope(p):
        u=logs*p
        tiny=u.abs()<1.e-4
        y=logs*torch.where(tiny,1.+u*(.5+u*(1./6.+u/24.)),u.expm1()/u)
        dy=logs.square()*torch.where(tiny,.5+u*(1./3.+u*(.125+u/30.)),
                                    (u*u.exp()-u.expm1())/u.square())
        yc=y-y.mean(0)
        return (yc*dy).sum(0)/yc.square().sum(0)
    lo=tensor([-32.,-32.]);hi=-lo
    valid((slope(lo)<0.)&(slope(hi)>0.),'Box-Cox bracket')
    for i in range(44):
        mid=(lo+hi)*.5
        negative=slope(mid)<0.
        lo=torch.where(negative,mid,lo)
        hi=torch.where(negative,hi,mid)
        if i%11==10:pulse()
    center=(lo+hi)*.5
    error=slope(center)
    print('Box-Cox root',out(center),'residual',out(error),flush=True)
    valid(error.abs()<1.e-9,'Box-Cox root')
    valid(center.abs()>1.e-10,'log-limit needed')
    tmp=(nv[:count]**center-1.)/center
    env={'torch':torch,'gla_lambs':center,'gla_mean':tmp.mean(dim=0),
         'gla_scale':tmp.amax(dim=0)-tmp.amin(dim=0)}
    # Top-level author code initializes CPU catalogues. Execute only the two
    # verbatim tensor functions with the contest-specific globals above.
    path=BASE/'vendor/HappyLens/lens/utils.py'
    mod=ast.parse(path.read_text())
    mod.body=[n for n in mod.body if isinstance(n,ast.FunctionDef)
              and n.name in ('nv_to_g1_g2','fit_get_mat_id')]
    if len(mod.body)!=2:raise ValueError('HappyLens version')
    exec(compile(mod,str(path),'exec'),env)
    h=torch.stack(env['nv_to_g1_g2'](*nv.unbind(-1)),dim=1)
    env['glass_catalog_params']=h[:count]
    probe=h[count:]
    snap={m:env['fit_get_mat_id'](probe,method=m) for m in ('M','E')}
    # Match the author's M convention (covariance itself, not its inverse).
    a=h[:count]-h[:count].mean(0)
    cov=a.T@a/(count-1)
    v=probe[:,None,:]-h[None,:count,:]
    metric=(v@cov*v).sum(-1)
    for m,dist in [('M',metric),('E',v.square().sum(-1))]:
        valid(dist.gather(1,snap[m][:,None])[:,0]-dist.amin(1)<1.e-12,'fit_get_mat_id mismatch')
    pulse()
    return h,metric,snap,center

def dedup(cat,allowed):
    # Preserve the first eligible catalogue name for each exact spectrum.
    ids=torch.arange(len(cat))
    good=allowed.clone()
    for off in range(0,len(cat),128):
        x=cat[off:off+128]
        match=(x[:,None,:]==cat[None,:,:]).all(-1)
        good[off:off+128]&=~(match & allowed[None,:] & (ids[None,:]<ids[off:off+128,None])).any(1)
    pulse()
    return ids[good]

def propose(task,flow,lift):
    start_s=time.monotonic()
    G,excluded,query,ids,bulk,absorb=inputs(task)
    names=list(G)
    data=tensor(list(G.values()))
    ok=torch.tensor([k not in excluded for k in names],device='cuda:0')
    F,d,C=data.unbind(-1)
    ok&=torch.isfinite(data).all(-1)&(F>d)&(d>C)&(C>1.)
    cat=data
    if bulk is not None:
        cat=torch.cat([data,tensor(bulk)],dim=-1)
        ok&=torch.isfinite(cat).all(-1)
    ix=dedup(cat,ok)
    q=tensor(query)
    rows,width=q.shape[:2]
    count=len(ix)
    x=torch.cat([data[ix],q.reshape(-1,3)])
    F,d,C=x.unbind(-1)
    nv=torch.stack([d,(d-1.)/(F-C)],1)
    valid(torch.isfinite(nv)&(nv>0.),'invalid query')
    h,m,snap,lam=happy(nv,count)
    z,lp,meta=encode(flow,lift,nv)
    def metric(t):
        return (t[None,:count]-t[count:,None]).square().sum(-1)
    def scaled(v):
        return v/v.topk(32,dim=1,largest=False,sorted=True).values[:,-1:].clamp_min(1.e-20)
    def gap(v):
        return scaled(metric(v))
    same=(x[count:,None]-x[None,:count]).abs().amax(-1)<1.e-11
    # Partial dispersion and absorption remain explicit, even for equal nd,Vd.
    if task=='w':
        # Same material-only span as waBuild (w6border.cuh). No geometry
        # distances here. Those enter the joint Schur graph for both arms.
        b=torch.cat([tensor(bulk)[ix],tensor(absorb).reshape(-1,3)])
        dispersion=torch.stack([50.*(F-C)/(d-1.),1350.*(.3*F-d+.7*C)/(d-1.)],1)
        primary=scaled((metric(x/.19)+metric(b/.13))/3.+metric(dispersion/.7))
        physical_name='waBuild span'
    elif task=='r':
        primary=gap(torch.stack([d/.12,(F-C)/.004,(.3*F-d+.7*C)/.00025],1))
        physical_name='r6lag matdist'
    else:
        primary=gap(nv/tensor([.12,20.]))
        physical_name='nd/Vd'
    secondary=gap(((d-C)/(F-C))[:,None])
    phys=.16*torch.log1p(secondary)
    if bulk is not None:
        same&=(b[count:,None]-b[None,:count]).abs().amax(-1)<1.e-11
        phys+=.1*torch.log1p(gap((b/.001).asinh()))
    density=(lp[count:,None]-lp[None,:count]).clamp(0.,20.)/20.
    happy_cost=.5*(torch.log1p(scaled(m))+torch.log1p(gap(h)))
    hybrid=.44*happy_cost+.35*torch.log1p(gap(z))+.21*torch.log1p(primary)+.08*density
    # Remove the archived spectrum even for virtual targets. Later optical
    # solvers can separately elect to retain each individual component.
    base=tensor([[G[k] for k in row] for row in ids]).expand(rows,width,3).reshape(-1,3)
    same|=(base[:,None]-x[None,:count]).abs().amax(-1)<1.e-11
    if task=='w':
        # Prohibit a degenerate E3/E4 cemented interface.
        same[3::8]|=(base[2:3,None]-x[None,:count]).abs().amax(-1)<1.e-11
    ranks={}
    for k,v in [('physical',torch.log1p(primary)),('hybrid',hybrid+phys)]:
        score=v.masked_fill(same,torch.inf)
        val,num=score.topk(96,dim=1,largest=False,sorted=True)
        valid(torch.isfinite(val),'short list')
        ranks[k]=ix[num].reshape(rows,width,-1)
    pulse()
    meta.update(physical=physical_name,box_cox=out(lam),unique=count,source_count=len(data),
        original_g1_g2_snap={k:out(ix[v].reshape(rows,width)) for k,v in snap.items()},
        paired_overlap_top16=out((ranks['physical'][...,:16,None]==ranks['hybrid'][...,None,:16]).any(-1).sum(-1)),
        seconds=time.monotonic()-start_s)
    print(task,meta,flush=True)
    return dict(names=names,ids=ids,query=query,diagnostics=meta,
                ranked={k:out(v) for k,v in ranks.items()})

def main(path):
    if path.exists():raise FileExistsError(path)
    start()
    with torch.inference_mode():
        flow,lift=load_flow()
        torch.set_default_dtype(torch.float64)
        report=dict(gpu=torch.cuda.get_device_name(),cuda_build=torch.version.cuda,torch=torch.__version__,
                    job=os.environ['GPUQ_JOB_ID'],official=False,
                    input_order='F,d,C',model='AbbeFlow v1 + HappyLens G1/G2',tasks={})
        for task in ('w','r','d'):
            try:
                report['tasks'][task]=propose(task,flow,lift)
            except (KeyError,ValueError,ArithmeticError) as err:
                # Preserve independent tasks on a catalogue or validation failure.
                report.setdefault('errors',{})[task]=str(err)
                traceback.print_exc()
            report['peak_cuda_allocated']=torch.cuda.max_memory_allocated()
            tmp=path.with_suffix('.partial')
            tmp.write_text(json.dumps(report,allow_nan=False)+'\n')
            tmp.replace(path)
        if not report['tasks']:raise RuntimeError('no validated proposal lists')
        print('wrote',path,flush=True)
if __name__=='__main__':
    main(Path(sys.argv[1]))
