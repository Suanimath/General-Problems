"""Exact orthogonal sequence of relaxations of the three-field RMS criterion.

No paraxial or Seidel approximation. The six nonnegative energies telescope
to the optical variance on the very same weighted finite rays. The split is
ordered: all wavelengths are independently centred before coupling fields.
"""
from audit import System,pupil
from r3_stationary import report
import numpy as np
from pathlib import Path
import json

PARTS=['skew_invariant','common_monochromatic_focus','axial_colour_coupling',
       'centroid_colour_coupling','flat_plane_coupling','refocus']


def lines(lens,angle,k,p):
    # Two unconstrained reference planes reconstruct the output slope
    # using audit.py's independent Cartesian sphere intersections.
    x=lens.trace(angle,k,p)[0]
    z=lens.z[-1]
    try:
        lens.z[-1]=z+32.
        t=lens.trace(angle,k,p)[0]
    finally:lens.z[-1]=z
    v=(t-x)/32.
    return x.T,v.T


def cloud(y,v,w):
    center=np.sum(y*w[:,None],axis=0)
    mean=np.sum(v*w[:,None],axis=0)
    assert max(abs(center[0]),abs(mean[0]))<1.e-9
    yy=y-center;vv=v-mean
    K=np.sum(vv*vv*w[:,None])
    best=-np.sum(yy*vv*w[:,None])/K
    val=np.sum((yy+best*vv)**2*w[:,None])
    return val,K,best,center,mean


def decompose(Y,U,W,entrance,angle):
    W=W/W.sum()
    rows=[];s0=[];s1=[];s2=[]
    invariance=[]
    for y,u in zip(Y,U):
        q,K,z,h,b=cloud(y,u,W)
        t=np.linalg.norm(u,axis=1)
        assert min(t)>1.e-10
        nu=np.column_stack((-u[:,1],u[:,0]))/t[:,None]
        d=np.sum(y*nu,axis=1)
        g=nu[:,1]
        H=np.sum(W*d*g)/np.sum(W*g*g)
        a=np.sum(W*(d-g*H)**2)
        if entrance is not None:
            # In air, angular momentum about the axis = (x uy-y ux)/sqrt(1+|u|^2).
            L=(y[:,0]*u[:,1]-y[:,1]*u[:,0])/np.sqrt(1.+t*t)
            L0=np.sin(np.deg2rad(angle))*entrance[0]
            invariance.append(float(np.max(abs(L-L0))))
        assert q+1.e-14>a>=0.
        s0.append(a)
        s1.append(q)
        s2.append((K,z))
        rows.append(dict(best_plane_um=z*1000.,intrinsic_um2=q*1.e6,
             skew_um2=a*1.e6,skew_height_mm=H,centroid_at_best_mm=(h+b*z)[1]))
    K,z=np.array(s2).T
    z0=K@z/K.sum()
    focus_cost=K@((z-z0)**2)/3.
    W3=np.tile(W/3.,3)
    var,k,d,ctr,slope=cloud(Y.reshape(-1,2),U.reshape(-1,2),W3)
    S=np.mean(s0)
    mono=np.mean(s1)
    terms=[S,mono-S,focus_cost,var-mono-focus_cost]
    assert min(terms)>-1.e-15
    return dict(angle=angle,per_colour=rows,first4=terms,mono_min_mm2=mono,best_mm2=var,K=k,best_z=d,
         max_angular_momentum_error=max(invariance,default=None),axis_height_mm=ctr[1])


def analyze(key,rings=16):
    d=report(key)
    assert d['eligible'] and d['official']
    lens=System(d)
    px,w=pupil(rings,4*rings)
    p,w=px[:,1:],w[1:]
    rows=[];truth=[]
    for angle in (0.,1.5,3.):
        Y,U=map(np.stack,zip(*(lines(lens,angle,k,p)for k in range(3))))
        r=decompose(Y,U,w,p*lens.radius if lens.idx==0 else None,angle)
        rows.append(r)
        B=Y-np.sum(Y*w[None,:,None],axis=1).mean(axis=0)
        actual=np.sum(B*B*w[None,:,None])/3.
        assert abs(actual-(r['best_mm2']+r['K']*r['best_z']**2))<1.e-15
        truth.append(actual)
    K=np.array([r['K']for r in rows])
    Z=np.array([r['best_z']for r in rows])
    zstar=K@Z/K.sum()
    energy=np.array([r['first4']+[r['K']*(r['best_z']-zstar)**2,r['K']*zstar**2]for r in rows])
    total=np.mean(truth)
    err=float(abs(energy.mean(axis=0).sum()-total))
    assert err<1.e-15 and abs(2500.*total-d['score'])<1.e-9
    for j,r in enumerate(rows):
        r['terms_um2']=dict(zip(PARTS,energy[j]*1.e6))
        r.pop('first4')
        if r['max_angular_momentum_error'] is not None:assert r['max_angular_momentum_error']<3.e-11
    q=dict(key=key,rings=rings,spokes=4*rings,official=d['score'],restored_score=2500.*total,
           telescope_error_mm2=err,optimal_common_shift_um=zstar*1.e3,
           merged_rms_um=1000.*np.sqrt(total),caustic_z_um=(Z*1.e3).tolist(),
           field_coupling_free_rms_um=1.e3*np.sqrt(np.mean([r['best_mm2']for r in rows])),
           percentages=dict(zip(PARTS,energy.mean(axis=0)/total*100.)),
           variance_um2=dict(zip(PARTS,energy.mean(axis=0)*1.e6)),fields=rows)
    return q


def run():
    cases=[]
    for key in ('r3focus','r2edge','nominal','r3split0','r3split1','r3exit0','r3exit1','r2pair01','r2fit180','r2bond15'):
        x=analyze(key)
        y=analyze(key,32)
        mismatch=max(abs(y['percentages'][k]-x['percentages'][k]) for k in PARTS)
        x['dense_shift_percentage_points']=mismatch
        x['dense_percentages']=y['percentages']
        cases.append(x)
        print(key,'pcts',np.round(list(y['percentages'].values()),4),'z',np.round(x['caustic_z_um'],3),
              'dense',round(mismatch,5))
    Path('runs/r3hamilton.json').write_text(json.dumps(cases,indent=2)+'\n')


if __name__=='__main__':run()

