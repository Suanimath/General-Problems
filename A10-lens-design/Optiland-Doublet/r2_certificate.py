"""Certify a local lower bound in seven shape directions plus focal length."""
import ctypes as ct
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from r2_curvature import hessian,SG
from r2_path import sine_cosine,grid,Interval,down,up


def compile_lib():
    subprocess.run(['g++','-std=c++17','-O3','-fPIC','-ffp-contract=off',
                '-fno-fast-math','-shared','r2_enclose.cpp','-o','r2_enclose.so'],check=True)


def certify(radius,delta,n):
    lib=ct.CDLL('./r2_enclose.so')
    lib.certify.argtypes=[ct.c_void_p]*6+[ct.c_int,ct.c_void_p]
    lib.certify.restype=ct.c_int
    report=json.loads(Path('models/r2edge.report.json').read_text())
    surf=report['prescription']['surfaces'][1:]
    lens=np.array([s['radius_mm']for s in surf]+[s['thickness_after_mm'] for s in surf])
    glass=np.array([g['refractive_indices_FdC']for g in report['geometry']['elements']])
    *_,H,R=hessian('r2edge',.0005,4)
    scale=SG*np.array([.01,.01,.01,10.,10.,10.,.1])
    ev,Q=np.linalg.eigh((H+R)[:7,:7])
    assert min(ev)>0.
    frame=np.eye(8)
    frame[:7,:7]=scale[:,None]*Q*np.sqrt(200./ev)
    angles=np.array([[p.pair()for p in sine_cosine(a)]for a in [0.,1.5,3.]])
    x,y,w=grid(n,4*n)
    nodes=np.column_stack((x,y,w/w.sum()))
    extent=np.array([radius]*7+[delta],dtype=float)
    response=np.zeros((3+8*2+8*8,2))
    def addr(x):
        assert x.flags.c_contiguous and x.dtype==np.float64
        return x.ctypes.data
    start=time.monotonic()
    ret=lib.certify(addr(lens),addr(glass),addr(frame),addr(extent),addr(angles),addr(nodes),
                    len(w),addr(response))
    print('seconds',time.monotonic()-start,'computed',ret,'expected',response.size)
    assert ret==response.size
    f0,score,score_box=response[:3]
    g0=response[3:11];g=response[11:19]
    H=response[19:].reshape(8,8,2)
    low=[]
    for j in range(7):
        e=Interval(H[j,j,0])
        for k in range(7):
            if k!=j:e=e-max(abs(H[j,k]))
        low.append(float(e.l))
    mu=min(low)
    print('intervals',f0,score,score_box,'mu',mu,'df',g[-1])
    gmag=np.max(abs(g0[:7]),axis=1)
    upper_shape=None
    upper_gain=None
    if mu>0.:
        upper_shape=float((Interval(gmag).square().total()/(2.*mu)).h)
        if g[-1,1]<0.:
            assert f0[1]<101. and 101.-f0[0]<delta
            upper_gain=float((Interval(upper_shape)+(Interval(101.)-f0[0])*(-g[-1,0])).h)
    print('gradient',gmag,'shape',upper_shape,'combined',upper_gain)
    print('H row lower',low)
    doc=dict(rings=n,spokes=n*4,at='r2edge',radius=radius,delta_efl_mm=delta,
           efl_mm=f0.tolist(),score_at_center=score.tolist(),score_box=score_box.tolist(),
           frame=frame.tolist(),variable_order=['c0','c1','c2','t0','gap','t1','defocus','efl'],
           coordinate_support_upper=(abs(frame)@extent).tolist(),gradient_at_center=g0.tolist(),
           gradient_on_box=g.tolist(),hessian_on_box=H.tolist(),gershgorin_lower=low,
           lambda_lower=mu,shape_only_gain_upper=upper_shape,total_gain_upper=upper_gain)
    if n==16:
        assert score[0]<=report['score']<=score[1]
    return doc


if __name__=='__main__':
    if sys.argv[1]=='build':compile_lib()
    else:
        fields=certify(float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]))
        Path('runs/'+sys.argv[1]+'.json').write_text(json.dumps(fields,indent=2)+'\n')
