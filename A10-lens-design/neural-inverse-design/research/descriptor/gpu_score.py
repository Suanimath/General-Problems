"""One shared final scalar objective and a separate six-term replay, on GPU."""
from base_dg import *
from gpu_runtime import Receipt
from ldg_cli import precheck
import sys
import jax
import jax.numpy as jnp
from lensgopt.optimization.objectives.double_gauss_objective import DoubleGaussObjective
from lensgopt.optics import optics,model,loss

class Scalar:
    def __init__(self,receipt):
        self.rc=receipt
        self.spec=precheck(Path(os.environ['LDG']),sys.executable)
        require(jax.config.x64_enabled and jax.default_backend()=='gpu','xf64')

    @lru_cache(None)
    def setup(self,free):
        mode='optimize' if free else 'paraxial_solve'
        m=DoubleGaussObjective(enable_grad=False,enable_hessian=False,sensor_z_mode=mode)
        require(m.cnst.target_effective_focal_length==CODE_F and m.n_x==18+int(free),'spec')
        m._f_loss=self.rc.wrap('author_'+mode,m._f_loss)
        def full(x,g):
            flat,d,n=m.factory._reconstruct_params(x,g)
            p=optics.compute_optical_properties(m.cnst,model.LensSystemVariables(flat,d,n))
            terms=loss.loss(m.cnst,flat,d,n)
            return terms,p.effective_focal_length,p.entrance_pupil_z,p.entrance_pupil_diameter,p.sensor_z,p.vertices_z,n
        return m,jax.jit(full)

    def __call__(self,design):
        free=bool(design['free'])
        require(design['f']==CODE_F and len(design['q'])==18+int(free),'specification')
        m,full=self.setup(free)
        q=np.array(design['q'],dtype=float);idx=np.array(design['ids'])
        require(idx.shape==(6,) and idx.dtype.kind in 'iu' and min(idx)>=0 and max(idx)<120,'material codes')
        t=perf_counter();u=process_time()
        # objective_theta is the release's score used when exporting a worker result.
        x=jnp.asarray(q,dtype=jnp.float64);g=jnp.asarray(idx,dtype=jnp.float64)
        value=float(m.objective_theta(np.r_[q,idx]))
        terms,efl,ep,epd,sensor,vertices,n=full(x,g)
        self.rc.check('six_terms_'+str(int(free)),terms)
        s=np.asarray(terms)
        require(np.isfinite(value) and abs(value-s.sum())<1.e-10*max(1.,value),'loss terms')
        return dict(q=design['q'],ids=idx,f=CODE_F,free=free,F=value,terms=dict(zip(CNAMES,s)),
            efl=float(efl),epl=float(ep),epd=float(epd),sensor=float(sensor),vertices_z=np.array(vertices),
            iors=np.array(n),feasible_box=inside(q,1.e-9),seconds=perf_counter()-t,cpu=process_time()-u,
            separate=True,delta=value-design['F'])

def replay(file,rc):
    file=Path(file)
    scorer=Scalar(rc)
    designs=read(file)
    diffs=[]
    for name,x in designs.items():
        v=scorer(x)
        save(file.parent/'author'/(name+'.json'),v)
        diffs.append(abs(v['delta'])/max(1.,abs(v['F'])))
    rc.sync()
    print(len(diffs),'max scaled',max(diffs,default=0.),flush=True)

if __name__=='__main__':
    require(os.environ.get('DG_GUARDED')=='1','use gpu_guard')
    r=Receipt(sys.argv[1])
    for f in sys.argv[2:]:replay(f,r)

