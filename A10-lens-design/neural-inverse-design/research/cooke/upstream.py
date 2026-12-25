"""Adapter for the public 412 example (BSD-3-Clause, see NOTICE.md)."""
import subprocess
import numpy as np
from pathlib import Path
from pyoptics import lens_optimization as lo, lens_landscape as ll, raytrace as rt, materials
REV='627038246b73dff5244c0377faaa4489c2de28f1'
WAVE=tuple(1e-6*x for x in [materials.LAMBDA_F, materials.LAMBDA_d, materials.LAMBDA_C])
START=[.04,-.005,-.04,.05,.02]
def check():
    folder=Path(lo.__file__).resolve().parents[1]
    def git(*args):
        return subprocess.check_output(['git','-C',str(folder),*args],text=True).strip()
    if git('rev-parse','HEAD')!=REV or git('status','--porcelain','--untracked-files=no'):
        raise RuntimeError('please use clean pinned pyoptics source')
def make(f=50,fn=4.5,field=20,g1='N-SK16',g2='N-F2',g3='N-SK16',t=(4,5,1.5,2,3,4),jac='2-point'):
    # Ordering, aiming, residuals and even initial variable scaling match 412.
    S=[]
    for c,d,glass in zip(START[:4]+[0.,START[4],-1./25],(*t,40),(g1,None,g2,None,None,g3,None)):
        props=dict(material=lo.GLASSES[glass]) if glass else dict(n_after=1.)
        if c==0: props['semi_diameter']=4.
        S.append(rt.Surface(1/c if c else np.inf,d,**props))
    radius=f/fn/2.
    s=rt.System(S,4,WAVE[1],field_angle=np.deg2rad(field),entrance_pupil_radius=radius,ray_aiming=False)
    variables=[lo.Curvature(i,(-.1,.1)) for i in (0,1,2,3,5)]
    operands=[lo.polychromatic_ray_errors(WAVE,fields=(0.,.7,1.),tolerance=.01)]
    solves=[lo.solve_curvature_for_efl(6,f),lo.solve_entrance_pupil(radius),lo.solve_paraxial_focus()]
    return lo.DampedLeastSquares(s,variables,operands,solves=solves,jac=jac)
def residual(opt,x):
    return opt.residuals(opt.system_at(np.asarray(x)))
if __name__=='__main__':
    check()
    from time import perf_counter
    opt=make()
    print('scale',opt._scale,'waves',WAVE,'rays',len(opt.residuals()),'MF',opt.merit())
    for wave in WAVE:
        s=lo._at_wavelength(opt.system,wave)
        print(s.n,s._pupils(),s.surfaces[-1].thickness)
    t=perf_counter()
    print(ll.local_search(opt,START,max_iterations=150))
    print('elapsed',perf_counter()-t)
