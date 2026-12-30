"""Continuous spherical separation, including independent manufacturing intervals."""
from .optics import cp, dump, pulse, require


def _shared(r,names):
    # A connected chain of glass slabs shares one mechanical semidiameter.
    out=r.copy()
    blocks=[]
    i=0
    while i<len(names):
        j=i
        while j<len(names) and names[j] is not None:j+=1
        if j==len(names):raise ValueError('missing exit surface')
        out[i:j+1]=r[i:j+1].max()
        blocks.append([i,j])
        i=j+1
    return out,blocks


def _sag(c,h):
    s=cp.sqrt(1.-(c*h)**2)
    return c*h*h/(1.+s),h*h/(s*(1.+s)),s


def _difference(a,b,h):
    # Rationalized difference for nearly concentric, nearly coincident surfaces.
    front,sf,f=_sag(a,h)
    back,sb,g=_sag(b,h)
    same=(b-a)*h*h*(1.+(a*h)*(b*h)/((1.+f)*(1.+g)))/(f+g)
    return cp.where(a*b>0.,same,back-front),sf,sb


def _envelope(lens,radii,errors,short):
    r=lens.rows
    n=len(r)
    h,blocks=_shared(radii+errors[:,2],lens.names)
    hmin,_=_shared(radii-errors[:,2],lens.names)
    thickness=r[:,1]-errors[:,1]
    hi=r[:,0]+errors[:,0]
    lo=r[:,0]-errors[:,0]
    rho=1.-cp.maximum(cp.abs(hi),cp.abs(lo))*h
    require(cp.isfinite(rho)&cp.isfinite(thickness),'nonfinite interval')
    result=dict(group_faces_inclusive=blocks,group_radius_mm=dump(h),
                cap_reserve_1_minus_abs_cr=dump(rho),
                min_spacing_mm=dump(thickness.min()),
                covers_spherical_caps=dump(cp.all(rho>0.)))
    if not result['covers_spherical_caps']:
        result.update(failed_faces=dump(cp.where(rho<=0.)[0]),separation_established=False)
        return result
    # Sensor is a plane with no limiting clear radius. At each pair use the
    # full common radial domain. Each spacing enters a gap with coefficient +1.
    # Sum from each starting face to retain sub-ulp gaps at large global z.
    distances=cp.cumsum(cp.triu(cp.broadcast_to(thickness,(n,n))),axis=1)
    lo=cp.concatenate((lo,cp.zeros(1,cp.float64)))
    i,j=cp.triu_indices(n+1,k=1)
    h_all=cp.concatenate((h,h.max().reshape(1)))
    radius=cp.minimum(h_all[i],h_all[j])
    diff,sf,sb=_difference(hi[i],lo[j],radius)
    center=distances[i,j-1]
    edge=center+diff
    low=cp.minimum(center,edge)
    require(cp.isfinite(low)&cp.isfinite(edge)&cp.isfinite(sf)&cp.isfinite(sb),
            'nonfinite separation')
    glass=cp.asarray([key is not None for key in lens.names],cp.bool_)
    slab=(j==i+1)&glass[i]
    # A slab's physical edge can move with its group radius. For increasing
    # separation the smallest admissible radius is its worst edge.
    ii=i[slab]
    small=_difference(hi[ii],lo[ii+1],hmin[ii])[0]
    worst=cp.minimum(edge[slab],center[slab]+small)
    rim=edge<center
    order=cp.argsort(low)
    show=order[:short]
    witness=cp.stack((i[show],j[show]),axis=1)
    result.update(separation_established=dump(cp.all(low>=0.)),
           min_gap_mm=dump(low.min()),min_sensor_gap_mm=dump(low[j==n].min()),
           interfering_pairs=dump(cp.stack((i[low<0.],j[low<0.]),axis=1)),
           slab_front=dump(ii),slab_edge_mm=dump(worst),
           slab_center_mm=dump(center[slab]),
           min_slab_edge_mm=dump(worst.min()) if any(lens.names) else None,
           witness_faces=dump(witness),witness_gap_mm=dump(low[show]),
           witness_radius_mm=dump(cp.where(rim[show],radius[show],0.)),
           witness_center_and_edge_mm=dump(cp.stack((center[show],edge[show]),axis=1)),
           edge_gradient_wrt_front_back_c=dump(cp.stack((-sf[show],sb[show]),axis=1)))
    pulse()
    return result


def inspect(lens,*,radii=None,tolerances=None,short=12,sampled=False):
    if not 1<=short<=128:raise ValueError('show 1–128 closest pairs')
    n=len(lens.rows)
    known=cp.maximum(lens.declared,lens.rows[:,2])
    source='declared'
    if radii is None:
        require(known>0.,'unknown radius: supply all assumed radii or use spot for a sampled envelope')
        rr=known
    else:
        u=cp.asarray(radii,cp.float64)
        if u.shape!=(n,):raise ValueError('one radius per surface required')
        if sampled:
            rr=cp.maximum(u,known)
            source='maximum of declared and sampled footprints'
        else:
            require(u>=known,'assumed radii must cover declared apertures')
            rr=u
            source='explicit assumed radii'
    require(cp.isfinite(rr)&(rr>0.),'nonpositive mechanical radius')
    zero=cp.zeros((n,3),cp.float64)
    out=dict(radius_source=source,sensor_index=n,
             scope='Spherical separation only. No mechanical tolerances inferred.',
             nominal=_envelope(lens,rr,zero,short))
    if tolerances is not None:
        err=cp.asarray(tolerances,cp.float64)
        if err.shape!=(n,3):raise ValueError('expected one [dc,dt,dr] row per surface')
        require(cp.isfinite(err)&(err>=0.),'nonnegative symmetric error sizes required')
        require(rr>err[:,2],'radius interval must remain positive')
        out['independent_box']=_envelope(lens,rr,err,short)
    return out
