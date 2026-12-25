"""J00, J01. Locked Optiland 3e objective and GlassExpert with per-trial restart."""
from shared import *
from time import perf_counter
from importlib.metadata import version
from argparse import ArgumentParser
import warnings
import hashlib
import scipy
from scipy.optimize import OptimizeResult
from optiland import optic,optimization,backend as be
from optiland.materials import Material,glasses_selection,get_nd_vd,downsample_glass_map

def scalar(x):return float(np.asarray(x).ravel()[0])
def check_version():
    require(version('optiland')==VERSION,'expected optiland=='+VERSION)
    be.set_backend('numpy')
    require(be.get_backend()=='numpy','requires NumPy CPU')
def selection():
    return glasses_selection(.4,.7,catalogs=['schott','ohara'])
def make(q=ORIGIN,g=START_G,spec=BASE_SPEC):
    op=optic.Optic()
    op.surfaces.add(index=0,radius=be.inf,thickness=be.inf)
    R=dict(zip(CURVED,q[:8]))
    M=dict(zip(MEDIA,g))
    for j,d in enumerate(q[8:]):
        opt=dict(index=j+1,radius=float(R.get(j,np.inf)),thickness=float(d))
        if j in M:opt['material']=M[j]
        if j==5:opt['is_stop']=True
        op.surfaces.add(**opt)
    op.surfaces.add(index=12)
    op.set_aperture(aperture_type='imageFNO',value=spec[1])
    op.fields.set_type(field_type='angle')
    for a in angles(spec):op.fields.add(y=float(a))
    for i,w in enumerate(WAVES):op.wavelengths.add(value=w,is_primary=i==1)
    return op
def problem(lens,spec=BASE_SPEC,variables=False):
    p=optimization.OptimizationProblem()
    w=lens.wavelengths.primary_wavelength.value
    for k,hy in enumerate(chief()):
        p.add_operand(operand_type='real_y_intercept_lcs',weight=1,
            target=spec[0]*be.tan(be.deg2rad(lens.fields.y_fields[k])),
            input_data=dict(optic=lens,surface_number=12,Hx=0,Hy=float(hy),Px=0,Py=0,wavelength=w))
    for hx,hy in lens.fields.get_field_coords():
        p.add_operand(operand_type='rms_spot_size',weight=10,target=0.,
            input_data=dict(optic=lens,surface_number=12,Hx=hx,Hy=hy,wavelength=w,num_rays=16,distribution='uniform'))
    if variables:
        for s in CURVED:p.add_variable(lens,'radius',surface_number=int(s+1),min_val=-500,max_val=500)
        for i,(l,h) in enumerate(zip(TLO,THI)):
            p.add_variable(lens,'thickness',surface_number=i+1,min_val=float(l),max_val=float(h))
        glasses=selection()
        for j in MEDIA:p.add_variable(lens,'material',surface_number=int(j+1),glass_selection=glasses)
    return p

def score(q,g,spec=BASE_SPEC,detail=True):
    candidates=selection()
    require(all(v in candidates for v in g),'catalog membership')
    lens=make(q,g,spec)
    p=problem(lens,spec)
    J=scalar(p.sum_squared())
    operands=np.array(p.residual_vector()).ravel()
    require(np.isfinite(J) and abs(J-operands@operands)<max(1.,J)*1.e-10,'merit identity')
    rows=dict(q=q,glasses=g,spec=spec,inside=inside(q),J=J,operands=operands,rms_um=100.*abs(operands[5:]),
        efl=scalar(lens.paraxial.f2()),epl=scalar(lens.paraxial.EPL()),epd=scalar(lens.paraxial.EPD()),
        n=[[scalar(lens.surfaces[j+1].material_post.n(w)) for j in MEDIA] for w in WAVES])
    if detail:
        z=[];path=[];intensity=[]
        for hx,hy in lens.fields.get_field_coords():
            r=lens.trace(hx,hy,WAVES[1],16,'uniform')
            a=np.stack([np.asarray(getattr(lens.surfaces,k)) for k in ('x','y','z')],axis=-1)
            path.append(a[1:,:,:]);z.append(a[-1,:,:2])
            if r is not None and hasattr(r,'i'):intensity.append(np.ravel(r.i))
        z=np.array(z)
        require(z.shape==(5,len(grid()),2) and np.isfinite(z).all(),'d pupil rays')
        rms=np.sqrt(np.mean(np.sum((z-z.mean(axis=1,keepdims=True))**2,axis=-1),axis=1))*1000
        require(np.max(abs(rms-rows['rms_um']))<1.e-6,'RMS')
        path=np.array(path)
        rows.update(xy=z,min_intensity=np.min(intensity) if intensity else None,
               heights=np.sqrt((path[:,:,:,:2]**2).sum(axis=-1)).max(axis=(0,2)))
    return rows
def build_table(guard):
    book={};t=perf_counter()
    names=selection()
    cache=DATA/'J00/progress.json'
    if cache.exists():book=read(cache)
    for j,name in enumerate(names):
        if name in book:continue
        with warnings.catch_warnings(record=True) as issues:
            warnings.simplefilter('always')
            mat=Material(name)
            n=[scalar(mat.n(w)) for w in WAVES]
            nd,vd=get_nd_vd(name)
            file=Path(mat._retrieve_file()[0])
            book[name]=dict(n=n,nd=nd,vd=vd,source='/'.join(file.parts[-3:]),
               sha256=hashlib.sha256(file.read_bytes()).hexdigest(),warnings=[a.category.__name__ for a in issues])
        if j%32==31:save(cache,book)
        guard.tick(j+1,len(names)+3)
    ordered={name:book[name] for name in names}
    ndvd={name:(v['nd'],v['vd']) for name,v in ordered.items()}
    representatives=list(downsample_glass_map(ndvd,7))
    r=dict(source=URL,optiland=VERSION,scipy=scipy.__version__,n=len(names),seconds_last=perf_counter()-t,
           kmeans=representatives,records=ordered)
    save(DATA/'J00/catalog.json',r)
    if cache.exists():cache.unlink()
    print('catalog',len(names),representatives,flush=True)
def baseline():
    check_version()
    out=DATA/'J00';guard=Guard(out)
    for tag,q,g in (('reference',PAPER,PAPER_G),('start',ORIGIN,START_G)):
        t=perf_counter()
        a=score(q,g)
        a.update(seconds=perf_counter()-t,**guard.metadata,version=VERSION)
        save(out/(tag+'.json'),a)
        print(tag,len(grid()),a['J'],a['efl'],a['epl'],a['rms_um'],a['n'][1],flush=True)
        guard.tick(int(tag=='start')+1,4)
    build_table(guard)
    guard.tick(4,4,True)

def native():
    check_version()
    out=DATA/'J01'
    guard=Guard(out)
    lens=make()
    task=problem(lens,variables=True)
    variables=list(task.variables)
    totals=[0,0]
    original=task.sum_squared
    def counted(*args,**kwargs):
        totals[0]+=1
        if totals[0]%16==0:guard.tick(totals[1],86)
        return original(*args,**kwargs)
    task.sum_squared=counted
    optimizer=optimization.GlassExpert(task)
    original_opt=optimizer.optimize
    trace=[]
    def run_step(*args,**kw):
        i=len(trace)
        entry=out/f'trial_{i:03}.json'
        g=[v.value for v in variables[19:]]
        x0=[v.value for v in variables[:19]]
        if entry.exists():
            r=read(entry)
            require(r['glasses']==g and np.allclose(x0,r['before'],rtol=1.e-12,atol=1.e-12),'restore order')
            for var,val in zip(variables,r['q']):var.update(val)
            task.update_optics()
            result=OptimizeResult(x=np.array(r['q']),fun=r['J'],nfev=r['nfev'],success=r['success'],status=r['status'])
        else:
            t=perf_counter();previous=totals[0]
            # A protection stop inside scipy may be resumed by replaying its
            # exact deterministic (point, merit) prefix. No approximate cache.
            prefix=out/'interrupted.tmp'
            prior=read(prefix) if prefix.exists() else dict(trial=i,glasses=g,points=[],seconds=0.)
            require(prior['trial']==i and prior['glasses']==g,'active trial mismatch')
            history=prior['points'];idx=0
            true_fun=optimizer._fun
            def logged(x):
                nonlocal idx
                key=hashlib.sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest()
                if idx<len(history):
                    rec=history[idx];idx+=1
                    require(rec[0]==key,'exact point replay diverged')
                    totals[0]+=1
                    return float.fromhex(rec[1])
                y=true_fun(x)
                history.append((key,float(y).hex()));idx+=1
                return y
            optimizer._fun=logged
            try:
                result=original_opt(*args,**kw)
            except SystemExit:
                prior['seconds']+=perf_counter()-t
                save(out/'active.json',prior)
                (out/'active.json').replace(prefix)
                raise
            finally:optimizer._fun=true_fun
            if prefix.exists():prefix.unlink()
            require(idx==result.nfev and idx==len(history),'native cost')
            r=dict(i=i,glasses=g,before=x0,q=result.x,J=float(result.fun),nfev=int(result.nfev),nit=int(result.nit),
                   counted=totals[0]-previous,success=bool(result.success),status=int(result.status),
                   seconds=perf_counter()-t+prior['seconds'])
            if not np.isfinite(r['J']):raise ArithmeticError('invalid native trial')
            save(entry,r)
            print('J01',i,r['nfev'],r['J'],round(r['seconds'],2),flush=True)
        trace.append(r)
        totals[1]=i+1
        guard.tick(i+1,86)
        return result
    optimizer.optimize=run_step
    result=optimizer.run(num_neighbours=7,maxiter=100,tol=1.e-6,verbose=False,disp=False,plot_glass_map=False)
    g=[v.value for v in variables[19:]];q=[scalar(v.variable.get_value()) for v in variables[:19]]
    info=score(q,g)
    require(abs(info['J']-float(result.fun))<1.e-8,'new optic replay')
    info.update(version=VERSION,**guard.metadata,trials=len(trace),nfev=sum(r['nfev'] for r in trace),
          local_seconds=sum(r['seconds'] for r in trace),current_calls=totals[0])
    save(out/'report.json',info)
    print('final',info['J'],info['glasses'],info['rms_um'],flush=True)
    guard.tick(86,86,True)
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--native',action='store_true')
    native() if p.parse_args().native else baseline()
