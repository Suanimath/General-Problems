"""Load the public CameraLensSimulation objective in the pinned CPU environment.
No edits to the upstream checkout. The 95.5 variant changes one field only.
"""
from base_dg import *
from argparse import ArgumentParser
from dataclasses import asdict
from importlib.metadata import version
import hashlib,subprocess
require(os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
from lensgopt.optimization.objectives.double_gauss_objective import DoubleGaussObjective
from lensgopt.optics import optics,model,loss
import lensgopt.parsers.lens_creation as parser
HERE=Path(parser.__file__).resolve().parents[2]

def validate():
    commit=subprocess.check_output(['git','-C',str(HERE),'rev-parse','HEAD'],text=True).strip()
    require(commit==UPSTREAM,'pin upstream commit')
    clean=subprocess.run(['git','-C',str(HERE),'diff','--quiet','HEAD','--','lensgopt']).returncode
    require(clean==0,'changed objective')
    require(jax.default_backend()=='cpu' and jax.config.x64_enabled,'CPU64')
    require(jax.__version__=='0.6.1','version')
def clean(a):
    def num(t):
        if np.isfinite(t):return float(t)
        if np.isposinf(t):return 'inf'
        if np.isneginf(t):return '-inf'
        return 'nan'
    return [num(v) for v in np.ravel(a)]

@lru_cache(maxsize=4)
def problem(f=CODE_F,free=False):
    obj=DoubleGaussObjective(enable_grad=False,enable_hessian=False,sensor_z_mode='optimize' if free else 'paraxial_solve')
    require(obj.cnst.target_effective_focal_length==CODE_F,'target changed')
    if f!=CODE_F:
        require(f==PAPER_F,'unknown target')
        obj.cnst=obj.cnst._replace(target_effective_focal_length=f)
    return obj

def inspect():
    root=DATA/'DG00';guard=Guard(root)
    validate()
    a=problem()
    b=problem(f=CODE_F,free=True)
    q,g=a.init_from_templates();qf,gf=b.init_from_templates()
    t=a.cnst;layout=asdict(a.optimization_layout)
    lo,hi=a.bounds()
    idx=layout['materials_optimized_idx']
    mat=t.ior_catalogs[idx[0]]
    names=[str(mat.get_glass_name_by_index(i)) for i in range(len(mat))]
    rows=np.array(mat.precomputed_iors)
    require(rows.shape==(len(mat),3),'index shape')
    require(all(np.allclose(np.array(t.ior_catalogs[j].precomputed_iors),rows) for j in idx),'catalog order')
    require(np.all(rows>1.4) and np.isfinite(rows).all(),'catalog validity')
    require(np.array_equal(g,gf),'initial glass ids')
    a0=[names[int(v)] for v in g]
    files=['lensgopt/optics/'+s+'.py' for s in ['optics','loss','model','shapes']]
    files+=['lensgopt/parsers/lens_creation.py','lensgopt/parsers/lenses/double_gauss_schott.txt']
    files+=[str(p.relative_to(HERE)) for p in (HERE/'lensgopt/materials/databases').glob('*.xlsx')]
    checks={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in files}
    entry=dict(commit=UPSTREAM,sha256=checks,template=clean(q),template_free=clean(qf),ids=g.astype(int),
       glasses=a0,target=t.target_effective_focal_length,epd=t.aperture.max_d,half_field=t.lens_field.max_field,
       field_factors=t.field_factors,nrow=t.n_rays_row,wavelengths=t.wavelengths,
       distance_z=clean(a.vars_template.distances_z),bounds=[clean(lo),clean(hi)],layout=layout,
       n=len(mat),indices=rows,names=names,jax=jax.__version__,jaxlib=version('jaxlib'),backend=jax.default_backend(),
       **guard.metadata)
    save(root/'input.json',entry)
    print('template',q,g,a0,'free',qf[-1],'catalog',len(mat),'target',entry['target'],flush=True)
    print('layout',layout,'dim',a.n_x,a.n_m,flush=True)
    guard.tick(1,1,True)

@lru_cache(maxsize=4)
def diagnostics(f,free):
    a=problem(f,free)
    def full(x,g):
        flat,d,n=a.factory._reconstruct_params(x,g)
        p=optics.compute_optical_properties(a.cnst,model.LensSystemVariables(flat,d,n))
        terms=loss.loss(a.cnst,flat,d,n)
        return terms,p.effective_focal_length,p.entrance_pupil_z,p.entrance_pupil_diameter,p.sensor_z,p.vertices_z,n
    return jax.jit(full)
def score(q,idx,f=CODE_F,free=False,separate=True):
    a=problem(float(f),bool(free))
    require(len(q)==a.n_x and len(idx)==a.n_m,'dimension')
    x=jnp.asarray(q,dtype=float);g=jnp.asarray(idx,dtype=int)
    start=perf_counter();cpu=process_time()
    s,efl,ep,epd,sensor,vertices,n=diagnostics(f,free)(x,g)
    s=np.asarray(s)
    value=a.objective_cont_int(x,g) if separate else float(s.sum())
    require(np.isfinite(value) and abs(value-s.sum())<1.e-10*max(1.,value),'loss vector')
    return dict(q=clean(q),ids=list(idx),f=f,free=free,F=value,terms=dict(zip(CNAMES,s)),efl=float(efl),
        epl=float(ep),epd=float(epd),sensor=float(sensor),vertices_z=np.array(vertices),iors=np.array(n),
        seconds=perf_counter()-start,cpu=process_time()-cpu,feasible_box=inside(q,1.e-9),separate=separate)
def original():
    root=DATA/'DG00'
    guard=Guard(root);validate()
    a=metadata()
    for i,free in enumerate((False,True)):
        dest=root/('original_'+str(int(free))+'.json')
        if dest.exists():continue
        q=np.array(a['template_free' if free else 'template'],float)
        g=a['ids']
        v=score(q,g,CODE_F,free)
        save(dest,v)
        print('DG00',free,v['F'],v['terms'],v['efl'],v['epl'],v['sensor'],flush=True)
        guard.tick(i+1,2,True)
def replay(file):
    file=Path(file)
    root=file.parent/'author';guard=Guard(root)
    validate()
    t=read(file)
    for j,(name,r) in enumerate(t.items()):
        path=root/(name+'.json')
        if path.exists():
            old=read(path)
            require(all(old[k]==r[k] for k in ['q','ids','f','free']),'stale replay')
            continue
        v=score(r['q'],r['ids'],r['f'],r['free'])
        v['delta']=v['F']-r['F']
        save(path,v)
        print(name,v['F'],v['efl'],v['terms'],v['delta'],flush=True)
        guard.tick(j+1,len(t))
if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('mode',choices=['inspect','original','replay'])
    ap.add_argument('file',nargs='?',type=Path)
    a=ap.parse_args()
    if a.mode=='inspect':inspect()
    elif a.mode=='original':original()
    else:replay(a.file)

