"""Small GPU-only scalar/batch optical checks. Never accesses held-out seeds."""
from gpu_score import *
from gpu_runtime import digest
from collections import Counter
import json,hashlib,gzip,re
from lensgopt.optics import shapes

def mask_fn(m):
    def mask(x,g):
        c=m.cnst
        curv,d,n=m.factory._reconstruct_params(x,g)
        props=optics.compute_optical_properties(c,model.LensSystemVariables(curv,d,n))
        angles=jnp.asarray(c.field_factors)*c.lens_field.max_field
        grid=optics.RayRMSSpotSize.create_grid_rays_angle_field_for_rms_spot(
            n_rays_row=c.n_rays_row,n_wl=len(c.wavelengths),r_ep=.5*props.entrance_pupil_diameter,
            z_ep=props.entrance_pupil_z,angles_z_deg=angles)
        chief=optics.RayRMSSpotSize.create_chief_rays(len(c.wavelengths),z_ep=props.entrance_pupil_z,angles_z_deg=angles)
        bundle=optics.RayRMSSpotSize.append_ray(grid,chief)
        rays,lost=optics.real_trace_forward_with_penalties(curv,model.LensSystemVariables.resolve_verticies_z(d),
                       c.num_parameters_per_surface,c.surface_types,n,props.limiting_vertices_z,props.up_corners_y,bundle,
                       shapes.Spheric(props.sensor_z,jnp.inf))
        return m.factory._evaluate_full(x,g),rays.mask,lost
    return mask

def summary_hlo(fn,x,g):
    text=fn.lower(x,g).as_text()
    def counts(k):return len(re.findall(r'\b'+k+r'\b|x'+k+r'[>,]',text))
    return dict(size=len(text),types={k:counts(k) for k in ['f16','bf16','f32','f64']},
                sha256=hashlib.sha256(text.encode()).hexdigest())

def profile(root,op):
    # A bounded trace includes only already warmed operations.
    trace=root/'profile'
    try:
        with jax.profiler.trace(str(trace),create_perfetto_link=False,create_perfetto_trace=False):
            op()
        paths=list(trace.rglob('*.trace.json.gz'))
        if not paths:return dict(issue='no trace json',count=0)
        raw=json.loads(gzip.decompress(paths[-1].read_bytes()))
        names={ev.get('pid'):ev.get('args',{}).get('name','') for ev in raw['traceEvents'] if ev.get('name')=='process_name'}
        pids={k for k,v in names.items()if 'gpu' in v.lower() or 'cuda' in v.lower()}
        hits=[e for e in raw['traceEvents'] if e.get('pid') in pids and e.get('ph')=='X']
        top=Counter(str(e.get('name',''))[:120] for e in hits)
        return dict(gpu=[names[k] for k in sorted(pids)],sha=digest(paths[-1]),count=len(hits),
                    names=top.most_common(12),event_microseconds_sum=sum(float(e.get('dur',0)) for e in hits))
    except (OSError,RuntimeError,ValueError) as err:
        return dict(issue=str(err)[:300],count=0)

def compare(a,b):
    a=np.asarray(a);b=np.asarray(b)
    require(a.shape==b.shape and np.array_equal(np.isfinite(a),np.isfinite(b)),'non-finite masks')
    f=np.isfinite(a)
    z=np.max(np.abs(a[f]-b[f])/np.maximum(1.,np.abs(b[f])),initial=0.)
    return float(z)

def run(where,archive):
    rc=Receipt(where)
    score=Scalar(rc)
    m,_=score.setup(False)
    x0,g0=m.init_from_templates()
    xx=[np.array(x0,float)];gg=[np.array(g0,float)]
    for q in list(read(DATA/'DG32/subset.json').values())[:7]:
        xx.append(np.array(q['q'][:18],float));gg.append(np.array(q['ids'],float))
    # Early proposals and a published best, deliberately including ray losses.
    de=np.load(archive/'cache.npz',allow_pickle=False)['a']
    for i in [*range(15),int(np.nanargmin(de[:,-1]))]:
        xx.append(de[i,:18]);gg.append(de[i,18:24])
    x=jnp.asarray(np.stack(xx));g=jnp.asarray(np.stack(gg))
    single=m.factory.make_jit_loss()
    batch=m.factory.make_vmap_loss()
    detector=mask_fn(m)
    scalar_terms=jax.jit(detector)
    batch_terms=jax.jit(jax.vmap(detector))
    out=dict(prescriptions=len(x),de_hash=digest(archive/'cache.npz'),upstream=UPSTREAM,
             hlo_single=summary_hlo(single,x[0],g[0]),hlo_batch=summary_hlo(batch,x,g))
    values=[];terms=[];masks=[]
    def look(fn,x,g,n,tag):
        z,mask,lost=fn(x,g)
        rc.check(tag,z,n)
        require(mask.devices()==lost.devices()=={rc.device} and mask.dtype==bool,'mask or device')
        mask=np.asarray(mask)
        counts=np.sum(mask.reshape(n,-1),axis=1)
        z=np.asarray(z)
        require(np.all(counts+np.asarray(lost)==6390) and np.all(z[...,1]==10*np.asarray(lost)),'loss count')
        return z,mask
    for i in range(len(x)):
        values.append(float(rc.check('single',single(x[i],g[i]))))
        a,b=look(scalar_terms,x[i],g[i],1,'single_terms')
        terms.append(a);masks.append(b)
    all_values=np.array(rc.check('batch',batch(x,g),len(x)))
    a,b=look(batch_terms,x,g,len(x),'batch_terms')
    values=np.array(values);terms=np.array(terms);masks=np.stack(masks)
    out.update(scalar=values,batch=all_values,mask_disagreements=np.count_nonzero(b!=masks),
               valid=np.sum(masks,axis=(1,2,3)),terms=terms,terms_batch=a,
               mask_hash=hashlib.sha256(b.tobytes()).hexdigest(),relative_delta=compare(all_values,values),
               term_delta=compare(a,terms),sum_delta=compare(values,terms.sum(axis=1)),
               same_order=bool(np.array_equal(np.argsort(all_values,kind='stable'),np.argsort(values,kind='stable'))))
    require(out['mask_disagreements']==0 and out['relative_delta']<1.e-8 and out['term_delta']<1.e-8,'GPU batch')
    require(np.min(out['valid'])<6390 and np.max(out['valid'])==6390,'mask coverage')
    save(where/'equivalence.json',out)
    print('relative',out['relative_delta'],'terms',out['term_delta'],'mask changes',out['mask_disagreements'],flush=True)
    # Inspect the unmodified JAX reverse gradient and a forward CUDA tangent packet.
    free=DoubleGaussObjective(enable_grad=True,enable_hessian=False,sensor_z_mode='optimize')
    q=next(iter(read(DATA/'DG32/subset.json').values()))
    v=jnp.array(q['q'],dtype=jnp.float64);ids=jnp.array(q['ids'],dtype=jnp.float64)
    gg=rc.check('free_gradient',free._f_grad(v,ids))
    require(gg.shape==(19,) and np.isfinite(np.array(gg)).all(),'free gradient')
    from gpu_bundle import Accelerator,DeviceSearch
    from search_cost import Meter,point
    z=point(q)[0]
    acc=Accelerator(rc)
    L=DeviceSearch(acc,Meter(dict(calls=1000,gradients=20,cpu_cap=3600,wall_cap=3600)))
    packet=L.packet('5c',5,0,1.)
    packet.work(z,True,True)
    def measured():
        with jax.profiler.TraceAnnotation('author_on_gpu'):
            rc.check('single',single(x[0],g[0]))
            rc.check('batch',batch(x,g),len(x))
            rc.check('free_gradient',free._f_grad(v,ids))
        with jax.profiler.TraceAnnotation('alternative_on_gpu'):
            packet.work(z,True,True)
    out['profiler']=profile(where,measured)
    out['cuda']=acc.export()
    out['gradient']=np.array(gg)
    rc.sync()
    save(where/'qualification.json',out)
    print('profile',out['profiler']['count'],'device events')
if __name__=='__main__':
    require(os.environ.get('DG_GUARDED')=='1','use gpu_guard')
    run(Path(sys.argv[1]),Path(sys.argv[2]))

