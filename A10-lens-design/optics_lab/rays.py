"""Incident-line replay and inverse pupil aiming. No optical work on host."""
from .optics import cp, dump, launch, module, pulse, require
from .paraxial import check_rows

OBS=('status surface x y sx sy launch_x launch_y steps aim_error min_flight '
     'nonstop_margin limiting_face op tau sag_error unit_error snell_error '
     'min_cos_i min_cos_t min_dz stop_margin aim_det aim_sigma_min replayed').split()
LOG='status x y z dx dy dz flight aperture_margin optical_path'.split()
STATUS={
    '1':'arrived','0':'unvisited','-1':'no real intersection or grazing',
    '-2':'negative flight','-3':'wrong cap or incidence','-4':'aperture',
    '-5':'critical or total internal reflection','-6':'non-forward direction',
    '-7':'singular initial aiming matrix','-8':'singular pupil mapping',
    '-9':'aiming line search stalled','-10':'aiming iteration limit',
    '-11':'nonfinite calculation','-12':'replay missed stop target',
}


def summarize(obs,aimed):
    """Summarize only successful paths. Return explicit failure indices separately."""
    require(cp.isfinite(obs),'nonfinite ray record')
    flat=obs.reshape(-1,len(OBS))
    valid=flat[:,0]==1.
    require(valid|((flat[:,0]<=-1.)&(flat[:,0]>=-12.)),'missing ray outcome')
    misses=cp.where(~valid)[0]
    out=dict(status_codes=STATUS,paths=len(flat),failures=len(misses),
             all_arrived=len(misses)==0,first_failed_flat_indices=dump(misses[:16]),
             failed_during_aim=dump((flat[misses,24]==0.).sum()),
             failure_surface_and_code=dump(flat[misses[:16],:2][:,::-1]))
    if not len(flat) or len(misses)==len(flat):return out
    good=flat[valid]
    diag=good[:,[15,16,17]].max(axis=0)
    out.update(max_sag_unit_snell_error=dump(diag),
               residuals_within_guard=dump((diag<cp.asarray([1.e-8,1.e-10,1.e-10])).all()),
               min_incident_transmitted_forward_cos=dump(good[:,18:21].min(0)),
               min_flight_mm=dump(good[:,10].min()))
    measured=good[good[:,12]>=0.]
    if len(measured):
        out['min_nonstop_margin_mm']=dump(measured[:,11].min())
    if aimed:
        out.update(max_aim_steps=dump(good[:,8].max()),max_aim_error_mm=dump(good[:,9].max()),
                   min_stop_margin_mm=dump(good[:,21].min()),
                   min_aim_singular_value=dump(good[:,23].min()),
                   aim_determinant_range=dump(cp.stack((good[:,22].min(),good[:,22].max()))))
    return out


def _trace(rows,rays,stop,pre,alpha,aimed,summary):
    check_rows(rows)
    if not isinstance(rays,list) or not 1<=len(rays)<=4096:
        raise ValueError('expected a list of 1–4096 rays')
    cols=3 if aimed else 4
    seeds=cp.asarray(rays,dtype=cp.float64)
    if seeds.shape!=(len(rays),cols):raise ValueError(f'expected rows with {cols} values')
    require(cp.isfinite(seeds),'nonfinite ray seed')
    if aimed:
        require((cp.abs(seeds[:,0])<90.)&((seeds[:,1:]**2).sum(axis=1)<=1.+2.e-15),
                'aim expects field in (-90,90) and a point on the unit disk')
    elif not -1<=stop<len(rows):
        raise ValueError('invalid stop index')
    if alpha is not None:
        if (not isinstance(alpha,cp.ndarray) or alpha.shape!=(len(rows),3) or alpha.dtype!=cp.float64):
            raise ValueError('expected (surface, F/d/C) attenuation in GPU doubles')
        require(cp.isfinite(alpha)&(alpha>=0.),'invalid bulk attenuation')
    if not summary and len(seeds)*3*(len(rows)+1)>240000:
        raise ValueError('large trace: use --summary or split the input')
    obs,log=_observe(rows,seeds,stop,pre,alpha,aimed,summary)
    out=summarize(obs,aimed)
    out.update(diagnostics_columns=OBS,axes='seed, F/d/C, column',has_bulk=alpha is not None,
               optical_path_origin='incident wavefront' if aimed else 'vertex plane')
    if summary:
        # Compact per-line status; preserve detailed witnesses of up to 16 misses.
        out['status_and_surface']=dump(obs[:,:,:2])
        miss=cp.where(obs[:,:,0].ravel()<0.)[0][:16]
        out['failed_observations']=dump(obs.reshape(-1,len(OBS))[miss])
    else:
        require(cp.isfinite(log),'nonfinite interface record')
        out.update(diagnostics=dump(obs),columns=LOG,records=dump(log),
                   record_axes='seed, F/d/C, surface including sensor, column')
    return out


def _observe(rows,seeds,stop,pre,alpha,aimed,summary):
    """Caller has validated shapes, precision and input domain."""
    m=module('trace.cu')
    obs=cp.empty((len(seeds),3,len(OBS)),cp.float64)
    log=cp.zeros((len(seeds),3,len(rows)+1,10) if not summary else (1,),cp.float64)
    data=cp.ascontiguousarray(rows)
    seeds=cp.ascontiguousarray(seeds)
    bulk=cp.zeros((len(rows),3),cp.float64) if alpha is None else cp.ascontiguousarray(alpha)
    pre=cp.ascontiguousarray(pre) if aimed else cp.empty(1,cp.float64)
    for start in range(0,len(seeds),512):
        count=min(len(seeds)-start,512)
        launch(m,'inspect',(count*3+127)//128,128,data,bulk,len(rows),
               seeds[start:start+count],count,stop,pre,int(aimed),int(not summary),
               obs[start:start+count],log if summary else log[start:start+count])
        pulse()
    return obs,log


def trace_seeds(rows,rays,*,stop=-1,alpha=None,summary=False):
    """Input rows: x, y, dx/dz, dy/dz at the first vertex plane."""
    return _trace(rows,rays,stop,None,alpha,False,summary)


def aim(lens,plan,rays,*,alpha=None,summary=False):
    """Input rows: field degrees, physical stop x/r, physical stop y/r."""
    if plan.rows.data.ptr!=lens.rows.data.ptr:raise ValueError('wrong paraxial plan')
    return _trace(lens.rows,rays,lens.stop,plan.before[lens.stop],alpha,True,summary)
