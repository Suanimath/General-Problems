"""Real-ray proposal scores in d power / reduced thickness coordinates."""
from itertools import combinations
from .optics import cp,dump,module,launch,require,pulse
from .cli import catalog,DIR
from .spot import spot
from .swap import _catalog


def _coordinates(n):
    r=n[:,1]-1.
    return cp.column_stack((n[:,1],(n[:,0]-n[:,2])/r,
                            (.30*n[:,0]-n[:,1]+.70*n[:,2])/r))


def _columns(lens,cat,report):
    jac=report['response']['jacobian']
    slots=jac['glass_slots']
    if any(lens.names[i+1] is not None for i in slots):
        raise ValueError('this d-line transfer chart requires air-spaced slabs')
    cost=report['fixed_sensor']
    sums=cp.asarray(cost['summed'],cp.float64)
    # G minus directional split, C, directional split. All are sums of
    # squared projections and have variance units, not RMS units.
    base=cp.stack((sums[0]+sums[3],sums[2]+sums[4],sums[1]))
    require(cp.isfinite(base)&(base>1.e-12),'degenerate anchor budget')
    def channels(name):
        v=cp.asarray(jac[name],cp.float64)
        return cp.stack((v[1]-v[3],v[2],v[3]))
    gc=channels('curvature_per_inv_mm')
    gt=channels('spacing_per_mm')
    gn=channels('post_index')
    abc=_coordinates(cat)
    scale=cp.asarray([.080,.004,.00025],cp.float64)
    features=[]
    for k,i in enumerate(slots):
        ref=lens.rows[i,3:]
        y=abc-_coordinates(ref[None])
        # Tangent in the coordinates (nd, inverse Abbe, secondary dispersion).
        # Changing nd at fixed relative dispersion scales n_lambda - 1.
        m=ref[1]-1.
        dn=y[:,:1]*((ref-1.)/m)
        dn[:,0]+=m*(.70*y[:,1]+y[:,2])
        dn[:,2]+=m*(-.30*y[:,1]+y[:,2])
        # Preserve both primary powers and the primary reduced thickness.
        compensation=gt[:,i]*lens.rows[i,1]/ref[1] - (
            gc[:,i]*lens.rows[i,0]+gc[:,i+1]*lens.rows[i+1,0])/m
        changes=(dn[:,None,:]*gn[None,:,k,:]).sum(2)+y[:,:1]*compensation
        norm=((y/scale)**2).sum(1)
        # Don't count a different catalog spelling of the same glass as a move.
        changed=cp.abs(cat-ref).max(axis=1)>1.e-12
        features.append(cp.ascontiguousarray(cp.column_stack((changes,norm,abc[:,1],changed)),
                                              dtype=cp.float64))
    return base,features


def proposals(src,task,model,names,width,penalties,save):
    path=DIR[task]/'models'/(model+'.optiland.json')
    lens=src.model(task,path)
    glass=catalog(src,task)
    labels,lookup,spectra,meta=_catalog(module('matrix.cuh','swap.cu'),glass,None)
    table={s:i for i,s in enumerate(names)}
    raw=cp.asarray([table[k] for k in labels],cp.int32)[lookup]
    cat=spectra[:,:3]
    info=spot(lens,src.plan(task,path),task,derivative=True)
    save('response_'+model,info)
    if not info['both_integrated']:raise ValueError('incomplete quadrature at anchor')
    base,cols=_columns(lens,cat,info['grid32x128'])
    require(cp.isfinite(cp.stack(cols)),'invalid glass proposal features')
    n=len(cat)
    mod=module('proposal.cu')
    p=cp.asarray(penalties,cp.float64)
    r=len(p)
    first=cp.arange(n,dtype=cp.int32)
    bucket=first%width
    stripe=cp.arange(width,dtype=cp.int32)
    values=cp.empty((r,2,n),cp.float64)
    ids=cp.empty((r,2,n),cp.int32)
    shortlist=[]
    records=[]
    for i,j in combinations(range(len(cols)),2):
        launch(mod,'pair_project',n*r,128,cols[i],cols[j],base,n,int(task=='doublet'),p,r,
               values,ids)
        # Rotate the catalog strata deterministically if more than one
        # penalty is present. Both methods see the same two-dimensional set.
        buckets=(bucket[None,:]+first[None,:]//width*cp.arange(r)[:,None])%width
        scores=cp.where(buckets[:,None,None,:]==stripe[None,None,:,None],values[:,:,None,:],cp.inf)
        choose=cp.argmin(scores,axis=3).astype(cp.int32)
        ri=cp.arange(r)[:,None,None]
        ai=cp.arange(2)[None,:,None]
        second=ids[ri,ai,choose]
        require((second>=0)&(second<n),'empty optical stratum')
        selected=cp.stack((choose,second),axis=-1)
        z=raw[selected]
        records.append(dict(pair=[i,j],catalog_ids=dump(z),
                            keys=dump(values[ri,ai,choose]),local_energy=dump(base)))
        shortlist.append((i,j,z))
        pulse()
    metadata=dict(catalog=meta,anchor=model,strata=width,penalties=penalties,pairs=records,
                  search='two distinct changes, d-power tangent; tilted energies are proxies',
                  arms=['dispersion_distance','real_ray_projection'])
    save('selection_'+model,metadata)
    return shortlist
