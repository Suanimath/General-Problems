"""Independent fixed-plane PSFs by blocked complex128 direct sums on CUDA.

No FFT approximation, no re-centring of individual wavelengths, no CPU PSF.
Use only exported champions and archived, non-held-out qualification inputs.
These images and their statistics are never used to tune a prescription.
"""
from argparse import ArgumentParser
from pathlib import Path
import os, time, hashlib
import numpy as np
import cupy as cp
from base_dg import read,save,require,DATA,EPD,CODE_F
from quality_dg import disk
from gpu_runtime import Receipt,digest
from gpu_verify import Verify,field_grid
from gpu_score import Scalar

LEVELS=((72,272),(112,448))
DELTA=.0005
N=200
RADIUS=(2.,5.,10.,20.,30.)
FREQ=(50.,100.)

def xy(n=N,dx=DELTA):
    return (cp.arange(n,dtype=cp.float64)-n//2)*dx

def direct(S,path,T,det,lam,stats,n=N,dx=DELTA,chunk=12544):
    """One plane per wavelength. Matrix i,j means the sample at x_i, y_j."""
    t0=time.perf_counter()
    start=cp.cuda.Event();end=cp.cuda.Event()
    start.record()
    dev=cp.cuda.Device().id
    require(all(z.device.id==dev and z.dtype==cp.float64 for z in (S,path,T,det,lam)),'complex128 input')
    B,M=T.shape
    require(S.shape==(B,M,2) and path.shape==det.shape==T.shape and lam.shape==(B,),'shape')
    centre=(cp.min(S,axis=1)+cp.max(S,axis=1))*.5
    phase=2.*cp.pi/lam[:,None]
    k=(S-centre[:,None,:])*phase[:,:,None]
    ratio=float(cp.max(cp.abs(k))*(2.*dx/cp.pi))
    require(ratio<1.,'intensity Nyquist')
    ph=phase*(path-path[:,0:1])
    C=(T*cp.sqrt(det))*cp.exp(1j*ph)
    grid=xy(n,dx)
    field=cp.zeros((B,n,n),dtype=cp.complex128)
    launches=0
    for j in range(0,M,chunk):
        s=slice(j,j+chunk)
        # Matrix of modulated x phases times the transpose of y phases.
        # This equals a direct type-1 non-uniform Fourier sum in two axes.
        A=cp.exp(1j*grid[None,:,None]*k[:,None,s,0])*C[:,None,s]
        Bmat=cp.exp(1j*grid[None,None,:]*k[:,s,None,1])
        field+=cp.matmul(A,Bmat)
        launches+=1
    value=cp.pi*(dx/lam[:,None,None])**2*cp.abs(field)**2
    require(field.dtype==C.dtype==A.dtype==Bmat.dtype==cp.complex128 and
        value.dtype==cp.float64 and field.device.id==value.device.id==dev,'actual complex128')
    end.record();end.synchronize()
    require(bool(cp.isfinite(value).all()),'finite direct PSF')
    stats.append(dict(cuda_id=dev,dtype=str(field.dtype),intensity=str(value.dtype),wavelengths=B,pixels=n,
          nodes=M,chunk=chunk,blocks=launches,multiply_adds=B*M*n*n,nyquist_ratio=ratio,
          time_s=time.perf_counter()-t0,event_ms=cp.cuda.get_elapsed_time(start,end)))
    return value

def metrics(energy,dx=DELTA):
    # Energy has already been divided by theoretical, infinite-plane flux.
    n=energy.shape[0]
    grid=xy(n,dx)
    rad=cp.hypot(grid[:,None],grid[None,:])*1.e3
    L=cp.asarray(RADIUS)
    ee=cp.sum(energy[None,:,:]*(rad[None,:,:]<=L[:,None,None]+1.e-9),axis=(1,2))
    fr=cp.asarray(FREQ)
    weight=cp.exp(-2j*cp.pi*fr[:,None]*grid)
    curves=cp.stack([energy.sum(axis=i) for i in (1,0)])
    otf=curves@weight.T
    require(otf.dtype==cp.complex128,'signed response')
    total=float(energy.sum())
    # Only quote radii lying within the largest disk fully in the image.
    r,inv=cp.unique(rad.ravel(),return_inverse=True)
    power=cp.bincount(inv.ravel(),weights=energy.ravel(),minlength=len(r))
    cdf=cp.cumsum(power)
    radii=[]
    for i in cp.searchsorted(cdf,cp.asarray([.5,.8],dtype=cp.float64)).get():
        i=int(i)
        radius=float(r[i]) if i<len(r) else np.inf
        radii.append(radius if radius<=(n//2-1)*dx*1.e3 else None)
    return dict(energy=total,ee=ee.get(),radii_um=RADIUS,peak_per_um2=float(cp.max(energy))/(1.e3*dx)**2,
        freq=FREQ,real=otf.real.get(),imag=otf.imag.get(),mtf=cp.abs(otf).get(),
        radius50_um=radii[0],radius80_um=radii[1],max_uncollected=max(0.,1.-total))

def airy(verify,stats,nr,nt):
    from cupyx.scipy.special import j0,j1
    coords,w=disk(nr,nt)
    p=cp.asarray(coords)
    ap=.5*EPD/CODE_F
    lam=float(verify.lam[0])
    S=ap*p
    move=cp.asarray([3.*DELTA,-5.*DELTA])
    phase=cp.stack([-S@move,cp.zeros(len(w),dtype=cp.float64)])
    image=direct(cp.stack([S,S]),phase,cp.broadcast_to(cp.asarray(w),(2,len(w))),
               cp.full((2,len(w)),ap*ap),cp.array([lam,lam]),stats)
    x=xy()
    b=2.*cp.pi*ap*cp.hypot(x[:,None]-move[0],x[None,:]-move[1])/lam
    ref=cp.pi*(ap*DELTA/lam)**2*cp.where(b==0.,1.,2.*j1(b)/cp.where(b==0.,1.,b))**2
    pointwise=float(cp.max(cp.abs(ref-image[0])))
    q=metrics(image[1])
    t=lam*cp.asarray(FREQ)/(2.*ap)
    theoretical=2.*(cp.arccos(t)-t*cp.sqrt(1.-t*t))/cp.pi
    arg=2.*cp.pi*ap*cp.asarray(RADIUS)*1.e-3/lam
    energy=1.-j0(arg)**2-j1(arg)**2
    d=abs(q['mtf']-theoretical.get()).max()
    de=abs(q['ee']-energy.get()).max()
    require(pointwise<1.e-9 and 0.<1.-q['energy']<.025 and d<1.-q['energy']+1.e-8 and de<.001,'Airy')
    return dict(nr=nr,nt=nt,max_pixel=pointwise,mtf_error=d,ee_error=de,metric=q)

def plane(verify,v,h,aim,nr,nt,stats):
    # Include 0 degrees as the first field to define an invariant d-line stop
    # radius. Off-axis measurements need that same reference even when batched
    # separately. The auxiliary axis pass is explicitly billed in audit stats.
    pupil,w=disk(nr,nt)
    fields=np.array([0.,h]) if aim and h>0. else np.array([h])
    data,heights,steps,base,_=verify.trace(v,fields,pupil,'psf',aim=aim)
    r=data[-1]
    T=cp.broadcast_to(cp.asarray(w),(3,len(w)))
    if aim:T=T*base[0,2]/r[...,17]
    signed=r[...,12]
    require(float(cp.min(signed))>1.e-9 and float(cp.min(T))>0.,'determinant and throughput')
    p=r[...,:2];s=r[...,2:4]
    flux=cp.sum(T,axis=1)
    mean=cp.sum(T[:,:,None]*p,axis=(0,1))/flux.sum()
    rms=1.e3*cp.sqrt(cp.sum(T[:,:,None]*(p-mean)**2)/flux.sum())
    yref=base[-3,0]
    path=r[...,4]+s[:,:,0]*mean[0]+s[:,:,1]*(mean[1]-yref)
    images=direct(s,path,T,signed,cp.asarray(verify.lam),stats)
    energy=images.sum(axis=0)/flux.sum()
    return dict(angle=h,nr=nr,nt=nt,aimed=aim,rms_um=float(rms),center=mean.get(),area=flux.get(),
           min_det=float(cp.min(signed)),min_forward=float(cp.min(steps[-1])),
           max_aim_error=float(cp.max(r[...,18])),poly=metrics(energy)),images/flux.sum()

def one(verify,v,h,aim,stats):
    a,A=plane(verify,v,h,aim,*LEVELS[0],stats)
    b,B=plane(verify,v,h,aim,*LEVELS[1],stats)
    delta=float(cp.sum(cp.abs(A-B))/cp.sum(B))
    T=b['poly']
    resolved=bool(delta<.001 and .96<T['energy']<1.001 and b['min_forward']>0.)
    return dict(coarse=a,fine=b,l1=delta,converged=resolved),cp.sum(B,axis=0).get()

def fixture_checks(v,tag,rows):
    key={'DG06_35':'DG06_trial_35','DG31_38':'DG31_trial_38'}[tag]
    ref=read(DATA/f'LD01a/{key}.json')
    require(ref['source']==v,'reference prescription')
    diffs={}
    for row in rows:
        y=row['fine']
        x=next(t['fine']for t in ref['psf']if t['h']==y['angle'] and (t['stop']>0.)==y['aimed'])
        for k in ('area','rms_um','center'):
            d=float(np.max(abs(np.asarray(y[k])-x[k])))
            diffs[k]=max(d,diffs.get(k,0.))
        for k in ('energy','ee','mtf','real','imag','peak_per_um2'):
            d=float(np.max(abs(np.asarray(y['poly'][k])-x['poly'][k])))
            diffs[k]=max(d,diffs.get(k,0.))
    require(max(diffs.values())<1.e-7 and all(r['converged'] for r in rows),'direct PSF vs previous NUFFT')
    return diffs

def main():
    p=ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('input',type=Path,nargs='+')
    p.add_argument('--fixture',action='store_true')
    p.add_argument('--fields',type=int,choices=(3,11,21),default=21)
    args=p.parse_args()
    require(os.environ.get('DG_GUARDED')=='1','use gpu_guard')
    store=args.root
    rc=Receipt(store);verify=Verify(rc);scorer=Scalar(rc)
    stats=[]
    cfg=dict(code=digest(__file__),rays=verify.sha,levels=LEVELS,fields=args.fields,fixture=args.fixture,
        dx_mm=DELTA,size=N,cupy=cp.__version__,uuid=rc.meta['uuid'])
    save(store/'psf_config.json',cfg)
    if args.fixture:
        require(len(args.input)==1 and args.fields==3,'fixture')
        save(store/'airy.json',[airy(verify,stats,*levels)for levels in LEVELS])
    labels=set()
    for src in args.input:
        for name,v in read(src).items():
            require(name not in labels and name.isidentifier(),'unique safe label')
            labels.add(name)
            identity=scorer(v)
            require(abs(identity['delta'])<1.e-10*max(1.,v['F']),'replay')
            angles=field_grid(args.fields)if args.fields!=3 else np.array([0.,9.8,14.])
            out=store/name
            out.mkdir(exist_ok=True)
            rows=[];images={}
            t=time.perf_counter()
            for h in angles:
                for aim in (False,True):
                    label=('stop' if aim else 'entrance')+'_%04d'%int(round(h*100))
                    try:ans,image=one(verify,v,float(h),aim,stats)
                    except ArithmeticError as ex:
                        if args.fixture:raise
                        ans=dict(issue=str(ex),angle=h,aimed=aim)
                    else:images[label]=image
                    rows.append(ans)
                save(out/'psf.json',dict(name=name,F=identity['F'],input=digest(src),records=rows,
                        elapsed=time.perf_counter()-t))
                print(name,h,'resolved',sum(bool(t.get('converged'))for t in rows),'of',len(rows),flush=True)
            np.savez_compressed(out/'power.npz',**images)
            if args.fixture:save(out/'nufft_check.json',fixture_checks(v,name,rows))
            rc.sync()
            save(store/'psf_cost.json',dict(sums=stats,bundles=verify.stats))
if __name__=='__main__':main()

