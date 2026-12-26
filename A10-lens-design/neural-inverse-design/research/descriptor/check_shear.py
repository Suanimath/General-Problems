"""LD01k. Does the projected detector need all three Gaussian invariants?
Diagnostic only. No optimizer, no score-based selection, no baseline reuse.
"""
from check_half import family
from base_dg import *
from quality_dg import point
from kernel import trace
import third_order as jet
import shear as s
import half_map as hm

def inspect(z,number,guard):
    a,b=hm.half(z),hm.half(z,True)
    # Deterministic, finite changes of both shape and the internal gap.
    # No glass interpolation is necessary to isolate the shear term.
    rand=np.random.default_rng([26122608,number])
    d=rand.uniform(-1.,1.,(2,6))*np.array([.12,.10,.08,.19,.13,.18])
    v=hm.variables(a)+d[0];w=hm.variables(b)+d[1]
    A=s.factor(hm.matrix(a),v,a[6]+1.1,a[9:])
    B=s.factor(hm.matrix(b),w,b[6]+1.3,b[9:],s.ray_for_right(a,b))
    Bfull=hm.factor(hm.matrix(b),w,b[9:])
    info=s.state(a,b,A,B)
    require(info['err']<2.e-9,'matrix identity')
    grid=np.array([.4,.28,.196,.1372,.09604,.067228,.0470596,.03294172,.023059204])
    f=info['f'];bfl=info['bfl']
    def four(bb,dist):
        return hm.join(np.stack([A,a,A,a]),np.stack([bb,bb,b,b]),dist)
    def mixed(t):return (t[0]-t[1])-(t[2]-t[3])
    def rays(X,eps):
        t=np.array([trace(x,family(eps),0,False,EPD*eps)[0][...,0]for x in X]).reshape(4,3,-1,2)
        return t[:,:,1:]-t[:,:,:1]
    def rms(t):return np.sqrt(np.mean(np.sum(t*t,axis=-1)))
    nominal=four(B,bfl)
    defocus=2.0
    shifted=four(B,bfl+defocus)
    half_fix=four(Bfull,bfl+defocus)
    base=jet.coefficients(nominal)
    bridge=base[2]-base[3]
    gamma=s.coefficient(info['right'],f,defocus)
    r0=mixed(base)
    r1=mixed(jet.coefficients(shifted))
    r2=mixed(jet.coefficients(half_fix))
    r3=mixed(jet.coefficients(nominal,ep=np.full(4,point_ep(a))))
    errors=np.array([max(abs(r0)),max(abs(r1-gamma*bridge)),max(abs(r2))])
    require(max(errors)<2.e-10,'jet disagreement')
    samples=[]
    for eps in grid:
        t=rays(nominal,eps);u=rays(shifted,eps);v=rays(half_fix,eps)
        raw=mixed(u)
        samples.append([rms(mixed(t)),rms(raw),rms(raw-gamma*(t[2]-t[3])),rms(mixed(v))])
        guard.tick(0,1)
    x=np.asarray(samples)
    slope=np.log(x[:-1]/x[1:])/np.log(grid[:-1,None]/grid[1:,None])
    return dict(reference=info,change=d,defocus=defocus,gamma=gamma,
                error=errors,defocus_jet=max(abs(r1[2:])),frozen_pupil_jet=max(abs(r3[2:])),
                pupil_change=point_ep(A)-point_ep(a),eps=grid,interaction=x,slope=slope,
                cost=dict(calls=len(grid)*12,rays=len(grid)*12*len(family(grid[0]))))
def point_ep(h):
    q=hm.product(hm.translation(FIXED[0]),hm.matrix(h))
    return q[1]/q[0]
def main():
    root=DATA/'LD01k';guard=Guard(root)
    rows=[]
    for i,(name,y) in enumerate(read(DATA/'DG32/subset.json').items()):
        dest=root/(name+'.json')
        if not dest.exists():
            z,g=point(y)
            save(dest,inspect(z,i,guard))
        rows.append(read(dest))
    slopes=np.median([v['slope']for v in rows],axis=0)
    details=dict(labels=['image','defocused','corrected','full_right'],n=len(rows),
           median_slopes=slopes,max_errors=np.max([q['error']for q in rows],axis=0),
           min_frozen_pupil_jet=min(q['frozen_pupil_jet']for q in rows),
           min_defocus_jet=min(q['defocus_jet']for q in rows),
           max_matrix_error=max(q['reference']['err']for q in rows),
           max_pupil_error=max(abs(q['pupil_change']-q['reference']['left'])for q in rows))
    save(root/'summary.json',details)
    print(slopes)
    print({k:v for k,v in details.items()if k!='median_slopes'})
if __name__=='__main__':main()

