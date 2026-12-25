"""C12. Independent real-stop Newton tracing and projected entrance area."""
import ctypes as ct
from dataclasses import asdict
from collections import Counter
from functools import lru_cache
from time import perf_counter
import numpy as np
from common import BASE,Guard,read,save
from model import Spec,ptr
from upstream import make,check,residual,WAVE,lo,rt,START
from disk import product
from geometry import clearance
lib=ct.CDLL(str(BASE/'libstop.so'))
lib.physical.argtypes=[ptr,ptr,ptr,ct.c_double,ct.c_double,ptr,ct.c_int,ptr]
lib.physical.restype=None
folder=BASE/'data/C12'
METHODS=('full','ring_mixed','no_fifth','ladder','reference')
probes=np.array([[0.,0.],[.8,0.],[-.8,0.],[0.,.8],[0.,-.8]])
def trace(s,h,uv):
    c=np.array([sf.c for sf in s.surfaces],float)
    t=np.array([sf.thickness for sf in s.surfaces],float)
    n=np.ascontiguousarray(s.n,dtype=float)
    uv=np.ascontiguousarray(uv,dtype=float)
    a=float(s.surfaces[4].semi_diameter)
    assert c.shape==(7,) and t.shape==(7,) and c[4]==0 and n.shape==(8,) and uv.shape[1]==2
    out=np.zeros((len(uv),22))
    lib.physical(c,t,n,h,a,uv,len(uv),out)
    return out

@lru_cache(maxsize=1)
def bundle():
    main=product(12,24)
    coarse=product(8,16)
    edge=np.linspace(0.,np.pi,33)
    positions=np.vstack([main[:,:2],coarse[:,:2],np.column_stack([np.sin(edge),np.cos(edge)]),np.zeros((1,2))])
    return np.ascontiguousarray(positions),main[:,2],coarse[:,2]
def cross(s,h):
    p=trace(s,h,probes)
    if np.any(p[:,0]):return dict(ok=False,issue='local trace')
    with np.errstate(all='ignore'):
        ray=s.rays(h,*probes.T,aim=True)
        bundle=s.trace(ray,clip=False)
    if not np.all(bundle.valid):return dict(ok=False,issue='external trace')
    stop=np.max(abs(bundle.points[5,:,:2]-p[:,16:18]))
    sensor=np.max(abs(bundle.points[-1,:,:2]-p[:,1:3]))
    vertex=ray.points[:,:2]-ray.points[:,2:3]*ray.directions[:,:2]/ray.directions[:,2:3]
    entrance=np.max(abs(vertex-p[:,7:9]))
    def shifted(d):
        shifted=rt.Rays(ray.points+d,ray.directions,ray.opl)
        return s.trace(shifted,clip=False,last=4).points[-1,:,:2]
    step=1.e-5
    A=np.stack([(shifted(d)-shifted(-d))/(2*step) for d in np.eye(3)[:2]*step],axis=2)
    err=np.max(abs(A-p[:,18:].reshape(-1,2,2)))
    if not np.isfinite([stop,sensor,entrance,err]).all():return dict(ok=False,issue='non-finite')
    return dict(ok=bool(max(stop,sensor,entrance,err)<1.e-6),stop=stop,entry=entrance,image=sensor,jacobian=err)
def integral(batch,sl,w,a,h):
    y=batch[:,sl,:]
    flux=(a*a*np.pi*np.cos(h)/3)*w[None,:]/y[:,:,3]
    weight=flux.sum()
    ybar=(y[:,:,2]*flux).sum()/weight
    variance=((y[:,:,1]**2+(y[:,:,2]-ybar)**2)*flux).sum()/weight
    return dict(rms_um=1000*np.sqrt(variance),area_mm2=weight,centroid_y=ybar)

def measure(s,spec,review=True):
    para=s.paraxial()
    aperture=float(s.surfaces[4].semi_diameter)
    pgood=abs(para.efl/spec.f-1.)<1.e-8 and abs(para.ep_radius*2*spec.fn/spec.f-1.)<1.e-8
    ret=dict(efl=para.efl,fn=para.f_number,stop_radius=aperture,paraxial_ok=pgood,ok=False)
    waves=[lo._at_wavelength(s,z) for z in WAVE]
    grid,fine,coarse=bundle()
    n=len(fine)
    failed=Counter()
    main=[];low=[];samples=[]
    maxfield=np.deg2rad(spec.field)
    if review:
        try:
            samples=[cross(s,h) for h in (0.,maxfield)]
        except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as e:
            samples=[dict(ok=False,issue=type(e).__name__)]
    ret['cross']=samples
    ok=bool(pgood) and all(r['ok'] for r in samples)
    dims=[]
    for h in np.linspace(0.,maxfield,9):
        z=np.array([trace(sw,h,grid) for sw in waves])
        failed.update(int(v) for v in z[:,:,0].ravel() if v!=0)
        dims.append(z)
        if (z[:,:,0]==0).all():
            main.append(integral(z,slice(n),fine,aperture,h))
            low.append(integral(z,slice(n,n+len(coarse)),coarse,aperture,h))
    allrays=np.concatenate(dims,axis=1)
    ret.update(failures=dict(failed),n_trace=allrays.shape[0]*allrays.shape[1])
    if failed:return ret
    radius=allrays[:,:,9:16].max(axis=(0,1))
    cap=clearance(s,radius)
    R=np.array([t['rms_um'] for t in main])
    A=np.array([t['area_mm2'] for t in main])
    R0=np.array([t['rms_um'] for t in low])
    A0=np.array([t['area_mm2'] for t in low])
    ret.update(geometric=cap,min_det=allrays[:,:,3].min(),min_dz=allrays[:,:,4].min(),
         aim_error=allrays[:,:,5].max(),newton_max=allrays[:,:,6].max(),fields=main,coarse=low,
         mean_rms=R.mean(),worst_rms=R.max(),mean_area=A.mean(),edge_area=A[-1],relative_area=A[-1]/A[0],
         equivalent_f=spec.f/(2*np.sqrt(A[0]/np.pi)),rms_disagreement=max(abs(R0/R-1)),
         area_disagreement=max(abs(A0/A-1)),min_gap=cap['min_gap'],
         ok=bool(ok and cap['cap_ok'] and allrays[:,:,5].max()<1.e-9))
    return ret

def check_candidate(opt,spec,x):
    try:
        y=opt.system_at(np.asarray(x))
        r=residual(opt,x)
        J=r@r
        v=measure(y,spec)
        v.update(merit=float(J) if np.isfinite(J) else None)
        return v
    except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as e:
        return dict(ok=False,issue=type(e).__name__)
def sample():
    spec=Spec()
    opt=make()
    for x in (START,[float(u) for u in read(BASE/'data/C03/cert/min00.json')['certificate']['center']]):
        v=check_candidate(opt,spec,x)
        print({k:z for k,z in v.items() if k not in ('fields','coarse')})
def study():
    check()
    guard=Guard(folder)
    completed=0
    for b in range(8):
        for row in read(BASE/f'data/C11/batch{b:04}.json'):
            i,g=row['i'],row['group']
            assert i<64 and g in (0,1)
            file=folder/f'group{g}-{i:02}.json'
            if not file.exists():
                t=perf_counter()
                spec=Spec(**row['spec'])
                opt=make(**asdict(spec))
                assessments={}
                for k in METHODS:
                    if k=='reference':
                        idx=row['ref']['best_id']
                        if idx is None:
                            assessments[k]=dict(ok=False,issue='no reference')
                            continue
                        x=row['ref']['runs'][idx]['x']
                    else:x=row['output'][k]['x']
                    assessments[k]=check_candidate(opt,spec,x)
                save(file,dict(group=g,index=i,results=assessments,seconds=perf_counter()-t))
            completed+=1
            if completed%16==0:print('C12',completed,flush=True)
            guard.tick(completed,128)
if __name__=='__main__':
    import sys
    if '--run' in sys.argv:study()
    else:sample()
