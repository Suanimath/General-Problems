"""W6 registered complex OTF. Diagnostics only. No running the optical judge."""
from .optics import cp, dump, pulse, require

ORDER = 'angle 0/10/20/30, line F/d/C, direction T/S'
GRIDS = ('grid256', 'grid512')
AXES = '0T 0S 10T 10S 20T 20S 30T 30S'
KEYS = ('real','imag','abs','envelope','width','lag','chief','rays')


def _line(values, n):
    if not isinstance(values, list) or len(values) != n:
        raise ValueError('wrong length for W6 vector')
    x = cp.asarray(values, dtype=cp.float64)
    if x.shape != (n,):
        raise ValueError('expected a flat W6 vector')
    return x


def _read(grid, size):
    """Check the slot identities against physical frequency, not just a label."""
    if grid['diagnostics_axis_order'] != ORDER or len(grid['diagnostics']) != 24:
        raise ValueError('unknown W6 grid')
    rows = cp.asarray([[d[k] for k in KEYS] for d in grid['diagnostics']], cp.float64)
    if rows.shape != (24,8):
        raise ValueError('expected scalar complex-OTF diagnostics')
    v = rows.reshape(4,3,2,8).transpose(0,2,1,3).reshape(8,3,8)
    wavelength = cp.asarray([.0004861327,.0005875618,.0006562725], cp.float64)
    # Width is a direction-cosine difference. W6 samples at 20 cycles/mm.
    lag_check = v[:,:,5]*cp.abs(v[:,:,4]) - 20.*(size-1)*wavelength
    mono = cp.hypot(v[:,:,0], v[:,:,1])
    z = v[:,:,:2].mean(axis=1)
    mtf = cp.hypot(z[:,0], z[:,1])
    bulk = _line(grid['mean_bulk_intensity_FdC'], 12)
    score = ((1.-mtf)**2).mean()
    free = ((1.-mono.mean(1))**2).mean()
    envelope = ((1.-v[:,:,3].mean(1))**2).mean()
    # Integer lattice form of the disk predicate avoids roundoff on a rim.
    side = 2*cp.arange(size,dtype=cp.int64)-(size-1)
    samples = ((side[:,None]**2+side[None,:]**2)<=(size-1)**2).sum()
    expected = cp.asarray([grid[k] for k in ('score','free_color_phase_score',
        'amplitude_envelope_score','min_mean_bulk_intensity')], cp.float64)
    if expected.shape != (4,):
        raise ValueError('expected scalar W6 scores')
    checks = {
        'nonfinite OTF': cp.isfinite(rows).all(),
        'monochromatic magnitude': (cp.abs(mono-v[:,:,2])<1.e-11).all(),
        'amplitude envelope': ((mono<=v[:,:,3]+1.e-10)&(v[:,:,3]<=1.+1.e-10)&(v[:,:,3]>=0)).all(),
        'F/d/C lag or grid size': ((cp.abs(lag_check)<1.e-10)&(v[:,:,5]>0.)&(v[:,:,5]<size)).all(),
        'pupil counts': (v[:,:,7]==samples).all(),
        'MTF ordering or phase': (cp.abs(mtf-_line(grid['mtf_TS'],8))<1.e-11).all(),
        'bulk transmission': ((bulk>0.)&(bulk<=1.+1.e-10)).all(),
        'score closure': (cp.abs(cp.stack((score,free,envelope,bulk.min()))-expected)<1.e-12).all(),
    }
    for label, passed in zip(checks, dump(cp.stack(list(checks.values())))):
        if not passed:
            raise ValueError(f'{size}: {label}')
    return v, mtf, cp.stack((envelope,free-envelope,score-free)), score, bulk.min()


def _shapley(x,y):
    # For player k use the coalitions without it ordered by size 0,1,1,2.
    mask = cp.asarray([[False,False,False],[True,False,False],[False,True,False],
                      [True,True,False],[False,False,True],[True,False,True],
                      [False,True,True],[True,True,True]], cp.bool_)
    z = cp.where(mask[:,None,:,None],y[None],x[None]).mean(axis=2)
    cost = (1.-cp.hypot(z[:,:,0],z[:,:,1]))**2/8.
    left = cp.asarray([[0,2,4,6],[0,1,4,5],[0,1,2,3]],cp.int32)
    right = left+cp.asarray([[1],[2],[4]],cp.int32)
    coeff = cp.asarray([2.,1.,1.,2.],cp.float64)/6.
    return ((cost[right]-cost[left])*coeff[None,:,None]).sum(axis=1).T


def _destructive_pairs(v):
    """D_ij = 2(|z_i||z_j| - z_i·z_j), robust even at small phase lags."""
    pair1 = v[:,[0,0,1]]
    pair2 = v[:,[1,2,2]]
    dot = (pair1[:,:,:2]*pair2[:,:,:2]).sum(2)
    prod = pair1[:,:,2]*pair2[:,:,2]
    cross = pair1[:,:,0]*pair2[:,:,1]-pair1[:,:,1]*pair2[:,:,0]
    return 2.*cp.where(dot>0.,cross**2/cp.where(dot>0.,prod+dot,1.),prod-dot)


def _invariant(x,y,m0,m1):
    # The angle shared by all colours of an axis can be changed independently
    # in either design. Squared moduli and the within-design pair terms survive.
    p0,p1 = x[:,:,2].sum(1),y[:,:,2].sum(1)
    factor = -(2.-m0-m1)/(72.*cp.where(m0+m1>0.,m0+m1,1.))
    factor = cp.where(m0+m1>0.,factor,0.)
    mono = (factor*(p1+p0))[:,None]*(y[:,:,2]-x[:,:,2])
    pairs = -factor[:,None]*(_destructive_pairs(y)-_destructive_pairs(x))
    # Share each interaction equally between its two colours.
    colors = mono+.5*(pairs[:,[0,0,1]]+pairs[:,[1,2,2]])
    return mono,pairs,colors


def _registration(v,m):
    # Local derivative for shifting one monochrome centroid in the existing
    # registration convention. Only the complex phase changes here.
    z = v[:,:,:2].mean(1)
    rot = z[:,1,None]*v[:,:,0]-z[:,0,None]*v[:,:,1]
    ok = m>1.e-12
    gain = (m-1.)/(12.*cp.where(ok,m,1.))
    derivative = -.12566370614359173*gain[:,None]*rot
    derivative = cp.where(ok[:,None],derivative,0.)
    require(cp.abs(derivative.sum(1))<1.e-12,'common translation derivative')
    return derivative,ok


def _compare(first,second):
    x,m0,b0,s0,t0 = first
    y,m1,b1,s1,t1 = second
    raw = _shapley(x[:,:,:2],y[:,:,:2])
    mono,pairs,colors = _invariant(x,y,m0,m1)
    axis = ((1.-m1)**2-(1.-m0)**2)/8.
    errors = cp.stack([cp.max(cp.abs(raw.sum(1)-axis)),
                       cp.max(cp.abs(colors.sum(1)-axis)),
                       cp.abs(axis.sum()-(s1-s0)), cp.abs((b1-b0).sum()-(s1-s0))])
    require(errors<1.e-12,'axis or colour decomposition did not close')
    grad,valid = _registration(y,m1)
    pulse()
    return dict(reference=dump(s0),candidate=dump(s1),delta=dump(s1-s0),
        axis_delta=dump(axis),axis_by_FdC=dump(raw),closure=dump(errors.max()),
        invariant_by_FdC=dump(colors),magnitude_FdC=dump(mono),
        interference_Fd_FC_dC=dump(pairs),phase_origin_difference=dump(colors-raw),
        shift_derivative_per_um=dump(grad),shift_derivative_defined=dump(valid),
        loss_terms=['amplitude_envelope','monochromatic_phase','registration'],
        loss_delta=dump(b1-b0),candidate_loss=dump(b1),
        fixed_magnitude_floor=dump(b1[0]+b1[1]),
        min_bulk=dump(t1),min_bulk_delta=dump(t1-t0))


def compare(old,new,size=256):
    """Compare one grid, specifying the pupil side length explicitly for 512."""
    return _compare(_read(old,size),_read(new,size))


def _report(r):
    if (r.get('independent_pass_with_fine_distortion') is not True
            or r.get('independent_pass') is not True or r.get('mode')!='dense'
            or r.get('rays_and_wave_valid') is not True):
        raise ValueError('dense W6 independent pass required')
    a,b = (_read(r[g],s) for g,s in zip(GRIDS,(256,512)))
    # Offsets and widths come from the chief and extreme rays, and therefore
    # do not depend on the sampling pitch of the diffraction pupil.
    require(cp.abs(a[0][:,:,[4,6]]-b[0][:,:,[4,6]])<1.e-10,'incompatible reference rays')
    diff = cp.max(cp.abs(b[1]-a[1]))
    fields = cp.asarray([r['max_delta_mtf'],r['rays']['failed'],r['mechanical']['pass'],
                         r['distortion']['fine_signed']],cp.float64)
    if fields.shape != (4,):
        raise ValueError('expected scalar audit checks')
    require((cp.abs(diff-fields[0])<1.e-11)&(diff<=.005)&(fields[1]==0.)&
            (fields[2]==1.)&(cp.abs(fields[3])<=.02),'audit checks contradict pass flags')
    return a,b


def attribute(old,new):
    a,b = _report(old),_report(new)
    out = {g:_compare(x,y) for g,x,y in zip(GRIDS,a,b)}
    delta = cp.stack([y[3]-x[3] for x,y in zip(a,b)])
    catalogs=old.get('catalog_sha256'),new.get('catalog_sha256')
    out.update(catalogs_match=(catalogs[0]==catalogs[1]) if all(catalogs) else None,
               reported_lens_sha256=[r.get('lens_sha256') for r in (old,new)],
               better_both=dump(cp.all(delta<0.)),
               direction_conflict=dump(cp.any(delta<0.)&cp.any(delta>=0.)),
               axis_order=AXES,official=False)
    return out
