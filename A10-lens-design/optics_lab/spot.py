"""Common-plane spot diagnostics with explicit pupil sampling and loss closure."""
from .optics import cp, dump, launch, module, pulse, require
from .rays import OBS, summarize
from .clearance import inspect as separation

TERMS=('directional_residual','directional_focus_split','between_colour_focus',
       'field_focus','lateral_colour')
GRIDS=((16,64,128,0),(32,128,256,1))


def _disk(mod,nr,na,rim,offset):
    N=nr*na+rim+1
    radial=cp.empty((nr,2),cp.float64)
    pts=cp.empty((N,3),cp.float64)
    launch(mod,'rings',1,64,nr,radial)
    launch(mod,'disk',(N+127)//128,128,radial,nr,na,rim,offset,pts)
    uv,w=pts[:,:2],pts[:,2]
    r2=(uv**2).sum(axis=1)
    # Check normalized area, moments and the unweighted chief/rim witnesses.
    require(cp.isfinite(pts).all() & (w[:nr*na]>0.).all() & (w[nr*na:]==0.).all()
            & (r2[:nr*na]<1.).all() & (cp.abs(r2[nr*na:-1]-1.)<2.e-14).all()
            & (r2[-1]==0.) & (cp.abs(w.sum()-1.)<2.e-13)
            & (cp.abs((w*r2).sum()-.5)<2.e-13)
            & (cp.abs((w*r2*r2).sum()-1./3.)<2.e-13)
            & (cp.abs((uv*w[:,None]).sum(axis=0))<2.e-13).all(),
            'invalid area quadrature')
    return pts


def _rays(mod,lens,plan,alpha,fields,pts):
    if plan.rows.data.ptr!=lens.rows.data.ptr:raise ValueError('wrong paraxial plan')
    n,N=len(lens.rows),len(pts)
    shape=(len(fields),3,N)
    size=len(fields)*3*N
    if size>100000:raise ValueError('please split the field grid')
    if alpha is None:
        alpha=cp.zeros((n,3),cp.float64)
    if alpha.shape!=(n,3) or alpha.dtype!=cp.float64:
        raise ValueError('expected attenuation per surface per wavelength')
    require(cp.isfinite(alpha)&(alpha>=0.),'invalid attenuation')
    obs=cp.empty(shape+(len(OBS),),cp.float64)
    radii=cp.zeros(shape+(n,),cp.float64)
    for first in range(0,size,4096):
        count=min(4096,size-first)
        launch(mod,'bundle',(count+127)//128,128,lens.rows,cp.ascontiguousarray(alpha),
               n,lens.stop,plan.before[lens.stop],cp.ascontiguousarray(fields),pts,N,
               first,count,obs,radii)
        pulse()
    return obs,radii


def _witness(indices,fields,pts):
    """Return exact aim inputs, including which wavelength detected the extremum."""
    k=indices%len(pts)
    f=indices//(3*len(pts))
    return dict(input_field_uv=dump(cp.column_stack((fields[f],pts[k,:2]))),
                line_index=dump((indices//len(pts))%3),node=dump(k))


def _decompose(x,v,weights,task,target):
    # x,v: field x spectral line x pupil x axis. Axis x = sagittal, y = tangential.
    w=weights[None,None,:,None]
    def mean(t):return (t*w).sum(axis=2)
    mx,mv=mean(x),mean(v)
    d=x-mx[:,:,None,:]
    u=v-mv[:,:,None,:]
    a,b=mean(u*u),mean(d*u)
    require(cp.isfinite(a)&(a>1.e-22)&cp.isfinite(b),'degenerate pupil slopes')
    Z=mean(d*d).sum(axis=(1,2))
    T=(b*b/a).sum(axis=(1,2))
    L=(b.sum(axis=2)**2/a.sum(axis=2)).sum(axis=1)
    H=b.sum(axis=(1,2))**2/a.sum(axis=(1,2))
    dx=mx-mx.mean(axis=1,keepdims=True)
    K=(dx*dx).sum(axis=(1,2))
    terms=cp.stack((Z-T,T-L,L-H,H,K),axis=1)*(1.e6/3.)
    # A second computation uses the common colour centroid directly.
    p=x-mx.mean(axis=1)[:,None,None,:]
    q=v-mv.mean(axis=1)[:,None,None,:]
    direct=mean(p*p).sum(axis=(1,2))*(1.e6/3.)
    closure=cp.abs(direct-terms.sum(axis=1))
    require((closure<2.e-9*(1.+direct))&(terms.min(axis=1)>-1.e-10*(1.+direct)),
            'spot budget not closed')
    total=terms.sum(axis=0)
    G=total[0]+total[1]+total[3]
    C=total[2]+total[4]
    focal=-1000.*b/a
    split=focal[:,:,0]-focal[:,:,1]
    # One unconstrained sensor movement for all rays, including lateral colour.
    # No movement is applied to the reported fixed-sensor merit.
    dz=-mean(p*q).sum()/mean(q*q).sum()
    gain=direct.sum()-mean((p+dz*q)**2).sum()*(1.e6/3.)
    out=dict(terms=TERMS,term_unit='um^2',per_field=dump(terms),summed=dump(total),
             G=dump(G),C=dump(C),fixed_sensor_sum_um2=dump(direct.sum()),
             field_rms_um=dump(cp.sqrt(direct)),moment_closure_um2=dump(closure),
             centroid_xy_mm=dump(mx),focus_shift_FdC_ST_um=dump(focal),
             sagittal_minus_tangential_FdC_um=dump(split),
             blue_minus_red_split_um=dump(split[:,0]-split[:,2]),
             free_common_sensor_shift_um=dump(1000.*dz),
             free_common_sensor_gain_um2=dump(gain))
    divisor={'rms':3125.,'doublet':1200.}.get(task)
    if divisor is not None:
        out.update(fixed_sensor_proxy=dump(direct.sum()/divisor),normalizer=divisor)
        if target is not None:
            limit=cp.asarray(target,cp.float64)
            require(cp.isfinite(limit)&(limit>0.),'invalid target')
            out.update(target=target,C_ceiling_if_G_fixed=dump(limit*divisor-G),
                       G_ceiling_if_C_fixed=dump(limit*divisor-C),
                       required_net_reduction_um2=dump(G+C-limit*divisor))
    return out,direct,terms


def _grid(lens,plan,task,alpha,target,settings,*,derivative=False):
    nr,na,rim,offset=settings
    ng=nr*na
    mod=module('trace.cu','pupil.cu')
    pts=_disk(mod,nr,na,rim,offset)
    obs,radii=_rays(mod,lens,plan,alpha,lens.fields,pts)
    summary=summarize(obs,True)
    result=dict(radial=nr,angular=na,rim=rim,azimuth_offset_steps=.351 if offset else 0.,
                axes='field, F/d/C, pupil (area then rim then chief)',rays=summary,
                fixed_sensor=None)
    if not summary['all_arrived']:
        misses=cp.where(obs[:,:,:,0].ravel()<0.)[0][:16]
        result['failure_witnesses']=_witness(misses,lens.fields,pts)
        return result,None
    if not summary['residuals_within_guard']:return result,None
    footprint=radii.reshape(-1,len(lens.rows))
    heights=footprint.max(axis=0)
    result.update(max_height_per_face_mm=dump(heights),
                  footprint_witnesses=_witness(footprint.argmax(axis=0),lens.fields,pts),
                  mechanical=separation(lens,radii=heights,sampled=True))
    ef=-1./plan.total[1,1,0]
    want=ef*cp.tan(cp.deg2rad(lens.fields[1:]))
    result['sampled_chief_distortion_d']=dump(obs[1:,1,-1,3]/want-1.)
    w=pts[:ng,2]
    if alpha is not None:
        intensity=cp.exp(-obs[:,:,:ng,14])
        result['mean_bulk_intensity_FdC']=dump((intensity*w).sum(axis=2))
    out,direct,terms=_decompose(obs[:,:,:ng,2:4],obs[:,:,:ng,4:6],w,task,target)
    result['fixed_sensor']=out
    if derivative:
        from .levers import spot_response
        result['response']=spot_response(lens,task,obs[:,:,:ng],pts[:ng],terms)
    pulse()
    return result,(direct,terms,heights)


def spot(lens,plan,task,*,alpha=None,target=None,derivative=False):
    if task=='wide' and target is not None:raise ValueError('no MTF from a geometric spot target')
    require(cp.abs(plan.total[1,1,0])>1.e-12,'afocal d line')
    result=dict(scope='uniform physical stop area, fixed sensor, geometric only',
                official=False,task=task)
    a,coarse=_grid(lens,plan,task,alpha,target,GRIDS[0],derivative=derivative)
    b,fine=_grid(lens,plan,task,alpha,target,GRIDS[1],derivative=derivative)
    result.update(grid16x64=a,grid32x128=b,both_integrated=coarse is not None and fine is not None)
    if result['both_integrated']:
        result.update(delta_field_um2=dump(fine[0]-coarse[0]),
                      delta_terms_um2=dump(fine[1]-coarse[1]),
                      delta_height_mm=dump(fine[2]-coarse[2]))
    return result
