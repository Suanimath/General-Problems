"""Exact local ABCD substitution, optional refitting and bounded top-k selection."""
from .optics import cp, dump, launch, module, pulse, require
from .paraxial import matrix
from .clearance import _shared

REASONS=('retained_pool','unchanged_slab','duplicate_adjacent_medium',
         'singular_compensator','nonfinite_or_unsupported_power','cap','d_closure')
TILE=32768


def attenuation(lens,bulk):
    if bulk is None:
        return cp.zeros((len(lens.names),3),cp.float64)
    x=cp.asarray([bulk[name] if name else [0.,0.,0.] for name in lens.names],cp.float64)
    if x.shape!=(len(lens.names),3):raise ValueError('three bulk coefficients required')
    require(cp.isfinite(x)&(x>=0.),'invalid bulk absorption')
    return x


def _catalog(mod,glass,bulk):
    if not 1<=len(glass)<=8192:raise ValueError('expected 1–8192 catalog entries')
    keys=sorted(glass)
    cat=cp.asarray([[*glass[key],*(bulk[key] if bulk is not None else (0.,0.,0.))]
                    for key in keys],cp.float64)
    if cat.shape!=(len(keys),6):raise ValueError('expected F/d/C index and bulk')
    eligible=cp.isfinite(cat).all(1)&(cat[:,:3]>1.).all(1)&(cat[:,3:]>=0.).all(1)
    original=cp.where(eligible)[0]
    cat=cp.ascontiguousarray(cat[original])
    if not len(cat):raise ValueError('no usable catalog entries')
    first=cp.empty(len(cat),cp.int32)
    launch(mod,'canonical',(len(cat)+127)//128,128,cat,len(cat),first)
    unique=cp.where(first==cp.arange(len(cat),dtype=cp.int32))[0]
    metadata=dict(labels=len(keys),admissible=len(cat),distinct=len(unique),
                  optical_key='n_FdC + alpha_FdC' if bulk is not None else 'n_FdC')
    return keys,original[unique],cp.ascontiguousarray(cat[unique]),metadata


def _buffers(n):
    return cp.empty(n,cp.float64),cp.empty(n,cp.int32),cp.empty((n,2),cp.float64)


def _reduce(mod,arrays,keep):
    # Always perform the first sort, even for a catalog smaller than keep.
    while True:
        n=len(arrays[0])
        groups=(n+255)//256
        nxt=_buffers(groups*keep)
        launch(mod,'select_k',groups,256,*arrays,n,keep,*nxt)
        if groups==1:return nxt
        arrays=nxt


def _rebuild(rows,indices,curvatures):
    """Directly propagate basis rays through every face, ignoring cached cuts."""
    a=cp.ones_like(indices[:,0])
    d=a.copy()
    b=cp.zeros_like(a)
    c=b.copy()
    prev=a
    petzval=cp.zeros_like(a)
    for j in range(len(rows)):
        cur=curvatures[:,j,None]
        n=indices[:,j]
        p=(n-prev)*cur
        c=c-p*a
        d=d-p*b
        a=a+rows[j,1]*c/n
        b=b+rows[j,1]*d/n
        petzval+=cur*(1./prev-1./n)
        prev=n
    return matrix(a,b,c,d),petzval


def _decode(lens,plan,i,j,cat,labels,lookup,old,weight,best,refit,with_bulk,task,follow):
    cost,ordinal,bends=best
    ok=cp.isfinite(cost)
    cost,ordinal,bends=cost[ok],ordinal[ok],bends[ok]
    if not len(cost):return dict(count=0,materials=[],replay=None)
    require((cost[1:]>cost[:-1])|((cost[1:]==cost[:-1])&(ordinal[1:]>ordinal[:-1])),
            'unstable shortlist order')
    ids=ordinal[:,None] if i==j else cp.stack((ordinal//len(cat),ordinal%len(cat)),axis=1)
    slots=[i] if i==j else [i,j]
    n=len(cost)
    rows=lens.rows
    base=cp.broadcast_to(rows[:,3:],(n,len(rows),3))
    indices=base.copy()
    indices[:,slots]=cat[ids,:3]
    curv=cp.broadcast_to(rows[:,0],(n,len(rows)))
    adjusted=curv.copy()
    adjusted[:,[i,j+1]]=bends
    full,petzval=_rebuild(rows,indices,adjusted)
    require(cp.isfinite(full)&cp.isfinite(petzval[:,:,None,None]),'nonfinite replay')
    a,c=full[:,:,0,0],full[:,:,1,0]
    ref=plan.total
    step=full[:,:,0,:]-ref[:,0,:]
    loss=((step/(1.+cp.abs(ref[:,0,:])))**2).sum(axis=(1,2))
    dtau=((cat[ids,3:]-old[slots,3:])*rows[slots,1,None]).sum(axis=1)
    total=loss+weight*(dtau**2).sum(axis=1)
    err=cp.abs(total-cost)
    require((err<2.e-11*(1.+cost))&(c[:,1]<0.)&(cp.abs(c)>1.e-12).all(axis=1),
            'cached swap disagrees with full-chain propagation')
    first=full[:,1,:,0]-ref[1,:,0]
    if refit:require(cp.abs(first)<1.e-10*(1.+cp.abs(ref[1,:,0])),'d-line compensation residual')
    out=dict(count=n,materials=[[labels[k] for k in row] for row in dump(lookup[ids])],
             ordinal=dump(ordinal),cost=dump(cost),geometric_cost=dump(loss),
             full_replay_abs_cost_error=dump(err),outer_curvatures_per_mm=dump(bends),
             efl_FdC=dump(-1./c),focus_from_sensor_mm=dump(-a/c),
             petzval_per_mm=dump(petzval),delta_AB_FdC=dump(step),
             delta_AC_d=dump(first))
    if with_bulk:
        out.update(delta_axial_optical_depth=dump(dtau),
                   axial_intensity=dump(cp.exp(-cp.maximum(
                       (rows[:,1,None]*old[:,3:]).sum(axis=0)+dtau,0.))))
    if i!=j:
        fixed=_rebuild(rows,indices,curv)[0] if refit else full
        a_only=plan.replace(i,indices[:,i])
        b_only=plan.replace(j,indices[:,j])
        out.update(fixed_interaction_AB_FdC=dump(
            (fixed-a_only-b_only+ref)[:,:,0,:]))
    if follow:
        from .replay import replay
        out['replay']=replay(lens,task,slots,out['materials'],cat[ids],bends,old,follow)
    return out


def search(lens,plan,glass,bulk,slots,keep=12,compensate=False,bulk_weight=0.,
           *,task=None,follow=0,cache=None):
    if not 1<=keep<=64:raise ValueError('keep must be 1–64')
    if not 0<=follow<=min(keep,8):raise ValueError('replay at most 8 shortlisted rows')
    if follow and (task not in ('wide','rms','doublet') or (task=='wide')!=(bulk is not None)):
        raise ValueError('replay requires a task and its matching absorption convention')
    if len(slots) not in (1,2) or (len(slots)==2 and slots[0]>=slots[1]):
        raise ValueError('one slot or two strictly increasing slots required')
    if any(not 0<=s<len(lens.names)-1 or lens.names[s] is None for s in slots):
        raise ValueError('each slot must begin a glass segment')
    if plan.rows.data.ptr!=lens.rows.data.ptr or plan.rows.shape!=lens.rows.shape:
        raise ValueError('plan does not belong to lens')
    weight=cp.asarray(bulk_weight,cp.float64)
    if weight.ndim!=0:raise ValueError('bulk weight must be scalar')
    require(cp.isfinite(weight)&(weight>=0.)&((weight==0.)|(bulk is not None)),
            'nonnegative bulk weight requires a known spectrum when nonzero')
    mod=module('matrix.cuh','swap.cu')
    if cache is None:
        keys,lookup,cat,metadata=_catalog(mod,glass,bulk)
    else:
        if task not in cache:cache[task]=(glass,bulk,_catalog(mod,glass,bulk))
        saved_glass,saved_bulk,packed=cache[task]
        if saved_glass is not glass or saved_bulk is not bulk:
            raise ValueError('refusing to reuse the catalog of a different snapshot')
        keys,lookup,cat,metadata=packed
    i,j=slots[0],slots[-1]
    rows=lens.rows.copy()
    # Include the largest known blank radius of each cemented group. A
    # negative radius still means the entire group is unspecified.
    radii,_=_shared(cp.maximum(rows[:,2],lens.declared),lens.names)
    rows[:,2]=radii
    old=cp.ascontiguousarray(cp.column_stack((rows[:,3:],attenuation(lens,bulk))))
    for s in slots:
        require(cp.abs(plan.replace(s,rows[s,3:])-plan.total)<2.e-11*(1.+cp.abs(plan.total)),
                'unchanged slab does not preserve original system')
    cut=cp.empty((3,3,2,2),cp.float64)
    launch(mod,'bridge',1,32,rows,i,j,plan.before,plan.after,cut)
    hist=cp.zeros(len(REASONS),cp.int32)
    candidates=len(cat) if i==j else len(cat)*len(cat)
    buf=_buffers(min(TILE,candidates))
    best=None
    for start in range(0,candidates,TILE):
        nt=min(TILE,candidates-start)
        launch(mod,'proposals',(nt+127)//128,128,rows,old,i,j,cut,plan.total,cat,
               len(cat),start,nt,int(compensate),weight,hist,*buf)
        tile=_reduce(mod,tuple(x[:nt] for x in buf),keep)
        if best is None:
            best=tile
        else:
            best=_reduce(mod,tuple(cp.concatenate(pair) for pair in zip(best,tile)),keep)
        pulse()
    require((hist.sum()==candidates)&(cp.isfinite(best[0]).sum()==cp.minimum(hist[0],keep)),
            'incomplete scan or top-k cardinality')
    result=_decode(lens,plan,i,j,cat,keys,lookup,old,weight,best,compensate,bulk is not None,
                   task,follow)
    pulse()
    return dict(slots=slots,outer_faces=[i,j+1],preserve_d_AC=compensate,
                catalog=metadata,reasons=dict(zip(REASONS,dump(hist))),candidates=candidates,
                bulk_weight=dump(weight),tile=TILE,shortlist=result,
                scope='Ranking uses only the paraxial proxy. Refer to optional replay for optical diagnostics.')
