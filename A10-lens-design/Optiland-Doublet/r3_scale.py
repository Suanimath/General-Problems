"""Certify a slope after analytically eliminating a common free image plane."""
import numpy as np
from pathlib import Path
import ctypes as ct
import tempfile,subprocess,time,json,sys
import r2_path as iv
from r3_stationary import exact,report


def derivatives(so,d):
    func=ct.CDLL(str(so)).moments
    func.argtypes=[ct.c_void_p]*4+[ct.c_int,ct.c_void_p,ct.c_void_p]
    func.restype=ct.c_int
    rows=d['prescription']['surfaces'][1:]
    assert d['prescription']['stop_surface']==0 and len(rows)==4
    x=np.array([s['radius_mm'] for s in rows]+[s['thickness_after_mm']for s in rows])
    g=np.array([e['refractive_indices_FdC'] for e in d['geometry']['elements']])
    angles=np.array([[v.pair()for v in iv.sine_cosine(a)]for a in [0.,1.5,3.]])
    px,py,q=iv.grid(16,64)
    nodes=np.column_stack((px,py,q/q.sum()))
    def evaluate(rho):
        domain=np.array(rho.pair())
        out=np.empty((3,7,2))
        args=[u.ctypes.data for u in (x,g,angles,nodes)]
        for v in (x,g,angles,nodes,domain,out):
            assert v.flags.c_contiguous and v.dtype==np.float64
        code=func(*args,len(q),domain.ctypes.data,out.ctypes.data)
        if not code:return None
        assert out.size==code and np.all(np.isfinite(out))
        return iv.Interval(out[:,:,0],out[:,:,1])
    return evaluate


def pack(ctr,box,h):
    # Taylor coefficients are derivatives divided by factorial. A single
    # box evaluation bounds both degree-six remainders, for value and slope.
    v=box[:,6];g=v*6.
    for k in range(5,0,-1):
        v=ctr[:,k]+h*v
        g=ctr[:,k]*float(k)+h*g
    return ctr[:,0]+h*v,g


def point(f0,rho,p,q):
    A,B,C=p[0],p[1],p[2]
    if C.l<=0:return None
    y=B/C
    D=A-B.square()/C
    E=q[0]-2.*y*q[1]+y.square()*q[2]
    value=2500.*D/(9.*rho.square())
    slope=2500.*(2.*D-rho*E)/(9.*f0*rho)
    return dict(score=value.pair(),slope_per_mm=slope.pair(),physical_shift_mm=(-y/rho).pair(),
                slope_energy=C.pair())


def certify(so,key,tag,pieces):
    now=time.monotonic()
    d=report(key)
    fun=derivatives(so,d)
    f0=iv.bracket(exact(d)[-1])
    domain=iv.Interval((f0/101.).l,(f0/99.).h)
    checks=[]
    # Split the natural interval extension separately from evaluation of
    # the final two polynomials. Narrow slices avoid loss from A' and B'.
    edges=np.linspace(domain.l,domain.h,pieces+1)
    assert edges[0]<=domain.l and edges[-1]>=domain.h
    for lo,hi in zip(edges,edges[1:]):
        mid=iv.box(float((lo+hi)/2.))
        ctr=fun(mid);outer=fun(iv.Interval(lo,hi))
        if ctr is None or outer is None:
            print('bad evaluation',lo,hi)
            continue
        inner=np.linspace(lo,hi,81)
        assert inner[0]==lo and inner[-1]==hi
        local=[]
        for a,b in zip(inner,inner[1:]):
            rho=iv.Interval(a,b)
            p,q=pack(ctr,outer,rho-mid)
            obj=point(f0,rho,p,q)
            if obj is None:break
            local.append(obj)
        if len(local)<80:
            print('unresolved',lo,hi)
            continue
        summary={k:[min(s[k][0]for s in local),max(s[k][1]for s in local)]for k in local[0]}
        summary.update(rho_interval=[float(lo),float(hi)],center=float(mid.l),
                       coefficients=np.stack((ctr.l,ctr.h),axis=-1).tolist(),
                       remainder=np.stack((outer.l[:,6],outer.h[:,6]),axis=-1).tolist())
        print('piece',len(checks),'slope',summary['slope_per_mm'],'time',round(time.monotonic()-now,2))
        checks.append(summary)
    ends=[]
    for rho in (f0/99.,iv.box(1.),f0/101.):
        v=fun(rho)
        obj=point(f0,rho,v[:,0],v[:,1])
        obj['rho']=rho.pair();ends.append(obj)
        print('endpoint',rho.pair(),obj['score'],obj['physical_shift_mm'])
    assert ends[1]['score'][0]<=d['score']<=ends[1]['score'][1]
    sign=len(checks)==pieces and max(x['slope_per_mm'][1] for x in checks)<0.
    obj=dict(design=key,pieces=pieces,order=6,successful=bool(sign),segments=checks,checks=ends)
    Path('runs/'+tag+'.json').write_text(json.dumps(obj,indent=2)+'\n')
    print('strict decrease',sign)


if __name__=='__main__':
    with tempfile.TemporaryDirectory()as td:
        so=Path(td)/'scale.so'
        subprocess.run(['g++','-std=c++17','-fno-fast-math','-ffp-contract=off','-O3','-fPIC',
                         '-shared','r3_scale.cpp','-o',str(so)],check=True)
        certify(so,sys.argv[1],sys.argv[2],int(sys.argv[3]))

