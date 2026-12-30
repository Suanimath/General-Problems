"""First variations on a fixed smooth ray branch. No optimization or refocus."""
from .optics import cp, dump, launch, module, pulse, require
from .rays import OBS

CHUNK=2048


def _pullback(lens,obs,pts,seeds):
    # Pupil axis contains quadrature samples only, or one chief for W6.
    F,N,n=len(lens.fields),len(pts),len(lens.rows)
    if obs.shape!=(F,3,N,len(OBS)) or pts.shape!=(N,3):
        raise ValueError('ray or pupil dimensions')
    if seeds.ndim!=5 or seeds.shape[:3]!=(F,3,N) or seeds.shape[-1]!=4:
        raise ValueError('expected (field,line,pupil,channel,x/y/sx/sy) derivatives')
    if any(x.dtype!=cp.float64 for x in (obs,pts,seeds)):
        raise ValueError('expected CUDA double inputs')
    C=seeds.shape[3]
    if not 1<=C<=4:raise ValueError('one to four merit channels')
    require((obs[:,:,:,0]==1.).all()&cp.isfinite(seeds).all(),'failed input or nonfinite loss')
    seeds=cp.ascontiguousarray(seeds)
    obs=cp.ascontiguousarray(obs)
    pts=cp.ascontiguousarray(pts)
    P=5*n+1
    rays=F*3*N
    tile=min(rays,CHUNK)
    work=cp.empty((tile,n,10),cp.float64)
    out=cp.empty((tile,C,P+1),cp.float64)
    valid=cp.empty(tile,cp.int32)
    grad=cp.zeros((C,P),cp.float64)
    stationarity=cp.zeros(C,cp.float64)
    mod=module('trace.cu','adjoint.cu')
    for start in range(0,rays,tile):
        num=min(rays-start,tile)
        out[:num].fill(0.)
        launch(mod,'pullback',(num+127)//128,128,lens.rows,n,lens.stop,lens.fields,pts,N,
               obs,seeds,C,start,num,work,out,valid)
        require((valid[:num]==1).all()&cp.isfinite(out[:num]).all(),'ray adjoint replay failed')
        grad+=out[:num,:,:P].sum(axis=0)
        stationarity=cp.maximum(stationarity,out[:num,:,P].max(axis=0))
        pulse()
    # Uniform scale maps c to c/s, distances and stop radius to s times
    # themselves. The linearized sensor heights scale, slopes do not.
    dc=-grad[:,:n]*lens.rows[:,0]
    dt=grad[:,n:2*n]*lens.rows[:,1]
    dr=grad[:,-1]*lens.radius
    scaled=dc.sum(axis=1)+dt.sum(axis=1)+dr
    xy=obs[:,:,:,None,2:4]
    slopes=obs[:,:,:,None,4:6]
    axes=(0,1,2,4)
    reference=(seeds[...,:2]*xy).sum(axis=axes)
    axial=(seeds[...,:2]*slopes).sum(axis=axes)
    scale_error=cp.abs(scaled-reference)
    axial_error=cp.abs(grad[:,2*n-1]-axial)
    scale=1.+cp.abs(dc).sum(1)+cp.abs(dt).sum(1)+cp.abs(dr)
    require((scale_error<=2.e-9*scale)&(axial_error<=2.e-9*(1.+cp.abs(axial)))
            &(stationarity<2.e-8),'scale, common-sensor or launch identity failed')
    checks=dict(launch_stationarity=dump(stationarity),scale_absolute_error=dump(scale_error),
                final_spacing_absolute_error=dump(axial_error),linearized_scale=dump(scaled))
    return grad,checks


def _table(lens,grad,names):
    n=len(lens.rows)
    slots=[i for i,x in enumerate(lens.names) if x is not None]
    return dict(channels=names,axes='channel, face; post_index uses glass_slots then F/d/C',
        curvature_per_inv_mm=dump(grad[:,:n]),spacing_per_mm=dump(grad[:,n:2*n]),
        glass_slots=slots,post_index=dump(grad[:,2*n:-1].reshape(len(names),n,3)[:,slots]),
        stop_radius_per_mm=dump(grad[:,-1]))


def spot_response(lens,task,obs,pts,terms):
    """Differentiate all three colours about the actual common image plane."""
    x=obs[:,:,:,2:4]
    v=obs[:,:,:,4:6]
    weights=pts[:,2][None,None,:,None]
    def mean(t):return (weights*t).sum(axis=2,keepdims=True)
    mx=mean(x)
    shift=mx-mx.mean(axis=1,keepdims=True)
    d=x-mx
    u=v-mean(v)
    a=mean(u*u)
    b=mean(d*u)
    require(a>1.e-22,'degenerate angular variance')
    r=b/a
    s=b.sum(axis=3,keepdims=True)/a.sum(axis=3,keepdims=True)
    h=b.sum(axis=(1,3),keepdims=True)/a.sum(axis=(1,3),keepdims=True)
    # d(b²/a)=2(b/a) db-(b/a)² da; covariance terms are already centred.
    full=cp.concatenate((d+shift,cp.zeros_like(d)),axis=-1)
    colour=cp.concatenate((shift+(s-h)*u,(s-h)*(d-(s+h)*u)),axis=-1)
    split=cp.concatenate(((r-s)*u,(r-s)*(d-(r+s)*u)),axis=-1)
    seeds=cp.stack((full,colour,split),axis=-2)*weights[...,None]*(2.e6/3.)
    grad,checks=_pullback(lens,obs,pts,seeds)
    # Separate G and C without another backward sweep.
    sums=terms.sum(axis=0)
    expected=2.*cp.stack((sums.sum(),sums[2]+sums[4],sums[1]))
    n=len(lens.rows)
    euler=-(grad[:,:n]*lens.rows[:,0]).sum(1)+(grad[:,n:2*n]*lens.rows[:,1]).sum(1)
    euler+=grad[:,-1]*lens.radius
    require(cp.abs(euler-expected)<2.e-7*(1.+cp.abs(expected)),
            'spot metric scaling identity failed')
    checks['homogeneity_absolute_error_um2']=dump(cp.abs(euler-expected))
    specs=[grad[0],grad[0]-grad[1],grad[1],grad[2]]
    names=['sum_um2','G_um2','C_um2','directional_split_um2']
    if task in ('rms','doublet'):
        specs.append(grad[0]/(3125. if task=='rms' else 1200.))
        names.append('fixed_sensor_proxy')
    pulse()
    return dict(jacobian=_table(lens,cp.stack(specs),names),checks=checks,
                check_channels=['sum_um2','C_um2','directional_split_um2'],
                scope='Local shape derivatives with re-aiming. No aperture, feasibility or active-set derivatives.')


def registration_response(lens,plan,states):
    """Chief-motion part of W6 derivatives, with each mono OTF shape held fixed."""
    from .contrast import _registration
    from .spot import _rays
    from .rays import summarize
    pts=cp.zeros((1,3),cp.float64)
    mod=module('trace.cu','pupil.cu')
    obs,_=_rays(mod,lens,plan,None,lens.fields,pts)
    rays=summarize(obs,True)
    if not rays['all_arrived'] or not rays['residuals_within_guard']:
        raise ValueError('chief ray did not replay')
    channels=[]
    errors=[]
    for state in states:
        v,m=state[:2]
        # W6 stores directions as (T,S); the trace uses (x,y)=(S,T).
        chief=v[:,:,6].reshape(4,2,3).transpose(0,2,1)[:,:,[1,0]]
        delta=cp.abs(chief-obs[:,:,0,2:4]).max()
        require(delta<2.e-9,'registered chief does not match this prescription')
        errors.append(delta)
        g,defined=_registration(v,m)
        require(defined,'phase derivative undefined at vanishing MTF')
        xy=1000.*g.reshape(4,2,3).transpose(0,2,1)[:,:,[1,0]]
        # Enforce the reference convention explicitly: only F-d and C-d move.
        xy[:,1]=-(xy[:,0]+xy[:,2])
        channels.append(cp.concatenate((xy,cp.zeros_like(xy)),axis=-1))
    seeds=cp.stack(channels,axis=2)[:,:,None,:,:]
    grad,checks=_pullback(lens,obs,pts,seeds)
    return dict(jacobian=_table(lens,grad,['registration256','registration512']),
                checks=checks,chief_max_error_mm=dump(cp.stack(errors)),rays=rays,
                scope='Chief registration term only. Excludes wavefront, pupil and amplitude changes.')
