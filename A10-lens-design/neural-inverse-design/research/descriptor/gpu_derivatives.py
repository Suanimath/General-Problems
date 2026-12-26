"""Cross-check two very different derivatives of the native CUDA objective.

Compare the author's reverse differentiation in radius coordinates with the
CUDA forward tangent bundle in scaled curvature coordinates. A separate
qualification only, never reads a held-out run or searches for a better lens.
"""
from base_dg import *
from gpu_score import Scalar,DoubleGaussObjective
from gpu_runtime import Receipt,digest
from gpu_bundle import Accelerator,DeviceSearch
from search_cost import Meter,point
import sys
import cupy as cp
import jax.numpy as jnp

def contraction(a,theta):
    u=cp.asarray(a['u'])
    h=cp.asarray(a['h'])
    f=cp.asarray(a['f'])
    g=2.*((u[:,0]@u[:,1:20])+(cp.minimum(h[:,0],0.)@h[:,1:20])+f[0]*f[1:20])
    r=cp.asarray(theta[:10])
    g[:10]*=-100./(r*r)
    require(g.shape==(19,) and g.dtype==cp.float64 and g.device.id==0,'CUDA derivative')
    return g.get()

def main(root):
    require(os.environ.get('DG_GUARDED')=='1','use gpu_guard')
    source=DATA/'DG32/subset.json'
    tests=read(source)
    require(len(tests)==16,'known tests')
    rc=Receipt(root)
    score=Scalar(rc)
    obj=DoubleGaussObjective(enable_grad=True,enable_hessian=False,sensor_z_mode='optimize')
    engine=Accelerator(rc)
    meter=Meter(dict(calls=10000,gradients=10000,wall_cap=3600,cpu_cap=3600))
    s=DeviceSearch(engine,meter)
    rows=[]
    for i,(name,x)in enumerate(tests.items()):
        require(x['free'],'explicit plane')
        y=score(x)
        require(y['terms']['dropped_x10']==0.,'discontinuous mask')
        q=np.asarray(x['q'],dtype=np.float64)
        ids=np.asarray(x['ids'],dtype=np.float64)
        z,_=point(x)
        for h in [0.,.05*(-1.)**i]:
            p=q.copy();p[18]+=h
            u=z.copy();u[18]+=h
            a=s.nominal(u,True)
            f=rc.check('scalar_free',obj._f_loss(jnp.asarray(p),jnp.asarray(ids)))
            g=rc.check('reverse_free',obj._f_grad(jnp.asarray(p),jnp.asarray(ids)))
            scalar=float(f)
            left=np.asarray(g)
            right=contraction(a,p)
            require(np.isfinite(left).all() and np.isfinite(right).all(),'finite derivative')
            delta=abs(left-right)
            diff=delta/np.maximum(1.,abs(left))
            norm=float(np.linalg.norm(left-right)/max(np.linalg.norm(left),1.e-14))
            rows.append(dict(name=name,plane_shift=h,author=scalar,independent=a['value'],F_error=abs(scalar-a['value']),
                        scaled_max=diff.max(),max_abs=delta.max(),relative_l2=norm,sensor_error=delta[18],
                        reverse=left,tangent=right))
    rec=dict(source=digest(source),code=digest(__file__),rows=rows,cuda=engine.export(),meter=meter.export())
    rec['maxima']={k:max(y[k]for y in rows)for k in ['F_error','scaled_max','max_abs','relative_l2','sensor_error']}
    rc.sync()
    save(root/'derivatives.json',rec)
    print('derivatives',len(rows),rec['maxima'],flush=True)
    require(rec['maxima']['F_error']<=1.e-10 and rec['maxima']['scaled_max']<1.e-8,'derivative agreement')
if __name__=='__main__':main(Path(sys.argv[1]))

