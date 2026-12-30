"""Dual-grid bounds for pure meridional colour registration at 20 cycles/mm."""
from .optics import cp, dump, pulse, require
from .contrast import AXES, _report

K=0.12566370614359173  # radians / micrometre
MOVING=[2,4,6]         # 10T, 20T, 30T
LOCKED=[0,1,3,5,7]     # symmetry axes
LEFT=[0,0,1]
RIGHT=[1,2,2]


def _translate(z,shift):
    """z[..., F/d/C, real/imag]; shift[..., F/d/C] in micrometres."""
    angle=K*shift
    c,s=cp.cos(angle),cp.sin(angle)
    r=(z[...,0]*c+z[...,1]*s).mean(axis=-1)
    i=(z[...,1]*c-z[...,0]*s).mean(axis=-1)
    return (1.-cp.hypot(r,i))**2/8.


def _boxes(side,radius):
    a=radius*((2.*cp.arange(side,dtype=cp.float64)+1.)/side-1.)
    f,c=cp.meshgrid(a,a,indexing='ij')
    return cp.stack((f.ravel(),cp.zeros(side*side,cp.float64),c.ravel()),axis=1)


def _lower(z,centres,width):
    """Optimistic loss per grid, field and square, from its three pairwise phase arcs."""
    # z is [grid, field, 3, 2]. Keep each pair's attainable dot product
    # inside its own arc. The three maxima need not be simultaneous.
    a=z[:,:,LEFT]
    b=z[:,:,RIGHT]
    dot=(a*b).sum(axis=-1)
    cross=a[...,1]*b[...,0]-a[...,0]*b[...,1]
    phi=cp.arctan2(cross,dot)
    amp=cp.hypot(z[...,0],z[...,1])
    prod=amp[:,:,LEFT]*amp[:,:,RIGHT]
    theta=phi[:,:,None,:]-K*(centres[:,LEFT]-centres[:,RIGHT])
    arc=K*width*cp.asarray([1.,2.,1.],cp.float64)
    nearest=cp.maximum(0.,cp.abs(cp.arctan2(cp.sin(theta),cp.cos(theta)))-arc)
    defect=4.*(prod[:,:,None,:]*cp.sin(.5*nearest)**2).sum(axis=-1)
    upper=cp.sqrt(cp.maximum(0.,amp.sum(axis=-1)[:,:,None]**2-defect))/3.
    return cp.maximum(0.,1.-upper)**2/8.


def _level(z,fixed,centres,half,gamma):
    lower=_lower(z,centres,half)
    centre_losses=_translate(z[:,:,None,:,:],centres)
    require(lower<=centre_losses+5.e-14,'phase-box lower bound excludes its own centre')
    shifts=cp.concatenate((centres,cp.zeros((1,3),cp.float64)))
    exact=cp.concatenate((centre_losses,_translate(z,cp.zeros(3,cp.float64))[:,:,None]),axis=-1)
    # max(S256,S512) dominates every convex combination of these two scores.
    # For each weight the fields separate, while each field's shift remains
    # common to both grids. Different fields can choose different boxes.
    g=gamma[:,None,None]
    supported=(g*lower[0]+(1.-g)*lower[1]).min(axis=-1).sum(axis=1)
    supported+=gamma*fixed[0]+(1.-gamma)*fixed[1]
    pick=(g*exact[0]+(1.-g)*exact[1]).argmin(axis=-1)
    selected=shifts[pick]
    # These are realizable phase rotations of the fixed arrays, not lenses.
    upper=_translate(z[None],selected[:,None,:,:]).sum(axis=-1)+fixed
    return supported,upper,selected


def bounds(report,*,target=.0028,shift_um=5.,side=64):
    """Bracket best max(grid scores) under bounded rigid translations only."""
    if side not in (16,32,64,128):raise ValueError('side must be 16, 32, 64 or 128')
    data=_report(report)
    z=cp.stack([grid[0][:,:,:2] for grid in data])
    score=cp.stack([grid[3] for grid in data])
    t=cp.asarray(target,cp.float64)
    r=cp.asarray(shift_um,cp.float64)
    if t.ndim or r.ndim:raise ValueError('scalar target and shift bound required')
    require(cp.isfinite(t)&(t>0.)&(t<1.)&cp.isfinite(r)&(r>=0.)&(r<=25.),
            'expected 0<target<1 and 0<=shift_um<=25 (half a period)')
    original=_translate(z,cp.zeros(3,cp.float64))
    require(cp.abs(original.sum(axis=1)-score)<1.e-12,'zero-shift loss mismatch')
    fixed=original[:,LOCKED].sum(axis=1)
    mono=cp.hypot(z[...,0],z[...,1]).mean(axis=-1)
    ideal=cp.maximum(0.,1.-mono)**2/8.
    free=ideal.sum(axis=1)
    locked=fixed+ideal[:,MOVING].sum(axis=1)
    gamma=cp.linspace(0.,1.,17,dtype=cp.float64)
    history=[]
    schedules=[cp.zeros((1,3,3),cp.float64)]
    achieved=[score[None,:]]
    lower=locked.max()
    upper=score.max()
    for k in (8,16,32,64,128):
        if k>side:break
        centres=_boxes(k,r)
        arc,values,samples=_level(z[:,MOVING],fixed,centres,r/k,gamma)
        lower=cp.maximum(lower,arc.max())
        upper=cp.minimum(upper,values.max(axis=1).min())
        require((lower<=upper+1.e-12)&(lower>=free.max()-1.e-12),'registration bracket did not close')
        achieved.append(values)
        schedules.append(samples)
        history.append(dict(side=k,lower=dump(lower),upper=dump(upper),
                            level_support_gamma=dump(gamma[arc.argmax()])))
        pulse()
    outcomes=cp.concatenate(achieved)
    idx=outcomes.max(axis=1).argmin()
    moves=cp.concatenate(schedules)[idx]
    full=cp.zeros((8,3),cp.float64)
    full[MOVING]=moves
    after=_translate(z,full)
    scores=after.sum(axis=1)
    require((cp.abs(scores-outcomes[idx])<1.e-12).all()&(cp.abs(moves)<=r+1.e-12).all()
            &(cp.abs(scores.max()-upper)<1.e-12),'shared-shift replay')
    # For each grid, ||delta MTF||_2 <= ||delta complex OTF||_F / sqrt(3).
    # Reverse triangle inequality gives this necessary change in at least one
    # grid beyond the best pure shifts, in the common registration convention.
    need=cp.sqrt(cp.asarray(24.,cp.float64))*cp.maximum(0.,cp.sqrt(lower)-cp.sqrt(t))
    return dict(axes=AXES,grids=[256,512],target=target,shift_limit_um=shift_um,
                input_scores=dump(score),unrestricted_phase_floor=dump(free),
                symmetric_unlimited_floor=dump(locked),lower_worst_grid=dump(lower),
                upper_worst_grid=dump(upper),bracket_width=dump(cp.maximum(0.,upper-lower)),
                progression=history,example_shifts_um_FdC=dump(full),
                example_scores=dump(scores),example_axis_delta=dump(after-original),
                target_excluded_in_model=dump(lower>t+1.e-12),
                example_below_target=dump(upper<t-1.e-12),
                necessary_extra_complex_change_frobenius=dump(need),
                scope='Rigid F/C displacements relative to d in 10T/20T/30T only. '
                      'Fixed mono OTF, same shifts on both grids. Floating-point bounds, not interval proof.')
