"""Independent CPU equations vs GPU port, limited to validation trajectory zero.

Running this file with --cpu-only imports no CuPy and touches no GPU.
The default invokes both paths and emits validation.csv.
"""
import argparse
import csv
import hashlib
import os
from pathlib import Path

import numpy as np
from scipy import fft

from reference import Cartesian, compact, shear_check
from symbols import CS, multipliers, work

HERE = Path(__file__).resolve().parent
H = 570*(2*np.pi/256)*.5/7
DT = H/190
CONDITIONS = ((32,2.,.001,1), (64,2.,.001,1), (64,3.,.001,1), (32,2.,.00005,0))


def save(name,rows):
    with (HERE/name).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validation_inputs(root,n,cells):
    k = np.fft.fftfreq(n,d=1/n)
    g = np.exp(-(k[:,None]**2+k[None,:n//2+1]**2)*(cells*2*np.pi/n)**2/24)
    fields = []
    for t in (250,32,0):
        path = root/f"frames-{4*(t//4):03d}.raw"
        if path.resolve().parent != root or path.stat().st_size != 4*256**2*4:
            raise ValueError("expected four-frame validation chunks")
        data = np.fromfile(path,dtype="<f4",count=256**2,offset=(t%4)*256**2*4)
        fine = fft.fft2(data.reshape(256,256).T.astype(float),norm="forward",workers=1)
        fields.append(g*compact(fine,n))
    return np.ascontiguousarray(fields)


def rel(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def flux_rhs(w):
    """NumPy mirror of the vorticity flux, including FFT normalization."""
    n = len(w)
    m,k = 3*n//2,n//2
    z = np.zeros((m,m//2+1),complex)
    z[:k,:k] = w[:k,:k]
    z[1-k:,:k] = w[1-k:,:k]
    u,v,a,b,field,dx,dy = np.fft.irfft2(multipliers(n)*z,norm="forward")
    half_visc = (CS[n]*2*np.pi/n)**2*np.sqrt(a**2+b**2)
    fx,fy = np.fft.rfft2([-u*field+half_visc*dx,-v*field+half_visc*dy])
    x = np.arange(m//2+1)[None,:]
    y = np.fft.fftfreq(m,d=1/m)[:,None]
    rhs = 1j*(x*fx+y*fy)/m**2
    # For eq. (23) the semi-discrete contribution to enstrophy is nonpositive.
    loss = np.mean(half_visc*(dx**2+dy**2))
    contraction = np.mean(field*np.fft.irfft2(rhs,norm="forward"))
    balance = float(abs(contraction+loss)/(1+loss))
    return compact(rhs,n),balance


def evolve(w,dt,cells,nu,axis):
    n = len(w)
    q = np.fft.fftfreq(n,d=1/n)[:,None]**2+np.arange(n//2+1)[None,:]**2
    force = np.zeros_like(w)
    if axis==1:
        force[4,0] = force[-4,0] = -2.
    else:
        force[0,4] = -2.
    force *= np.exp(-q*(cells*2*np.pi/n)**2/24)
    a = np.array([0.,.1496590219993,.3704009573644,.6222557631345,.9582821306748,1.])
    b = [0.,-.4178904745,-1.192151694643,-1.697784692471,-1.514183444257]
    c = [.1496590219993,.3792103129999,.8229550293869,.6994504559488,.1530572479681]
    coeff = dt*.5*np.diff(a)[:,None,None]*(nu*q+.1)
    out = []
    for _ in range(8):
        acc = 0.
        for j in range(5):
            rhs,_ = flux_rhs(w)
            acc = rhs+b[j]*acc+force
            w = ((1.-coeff[j])/(1.+coeff[j]))*w + dt*c[j]/(1.+coeff[j])*acc
        out.append(w)
    return out


def cpu_check(root):
    shear = shear_check()
    print("shear mode, eqs. (23) and (21)",*shear,flush=True)
    # Exercise the third published coefficient without an additional data read.
    z = np.zeros((128,65),complex)
    z[2,5],z[-4,3] = .3j,.2
    ref = Cartesian(128)
    assert rel(flux_rhs(z)[0],ref.curl(ref.explicit(ref.initial(z)))) < 2.e-12
    cases,rows = [],[]
    for n,cells,nu,axis in CONDITIONS:
        x = validation_inputs(root,n,cells)
        ref = Cartesian(n,"smag",cells,nu,axis)
        first,output = ref.predict(x[0],8,DT)
        reference = [first]+[ref.curl(ref.explicit(ref.initial(w))) for w in x[1:]]
        mirror = [flux_rhs(w) for w in x]
        rhs_error = max(rel(pair[0],v) for pair,v in zip(mirror,reference,strict=True))
        loss_error = max(pair[1] for pair in mirror)
        states = evolve(x[0],DT,cells,nu,axis)
        field_error = max(rel(a,b) for a,b in zip(states,output,strict=True))
        if not (rhs_error<2.e-11 and loss_error<2.e-11 and field_error<1.e-11):
            raise AssertionError((n,rhs_error,loss_error,field_error))
        row = dict(n=n,cells=cells,nu=nu,axis=axis,Cs=CS[n],model="smag",
                   frames="250 32 0",steps=8,fft_per_step=int(work("smag",n)))
        rows.append(dict(**row,rhs_cpu_max_rel=rhs_error,field_cpu_max_rel=field_error,
                         enstrophy_residual=loss_error))
        cases.append((row,x,reference,output))
        print("CPU",n,cells,nu,axis,rhs_error,field_error,loss_error,flush=True)
    return cases,rows


def gpu_check(cases):
    from smag import Smag
    results = []
    for row,x,ref,output in cases:
        n,cells,nu,axis = [row[key] for key in ("n","cells","nu","axis")]
        sim = Smag(n,"smag",len(x),4,interval=4*DT,cells=cells,nu=nu,axis=axis)
        try:
            p = sim.rhs(x)
            first,_,_ = sim.run(x,1)
            second,stats,_ = sim.run(None,1)
            y,obs,timing = sim.run(x,2)
            if not (np.array_equal(first[-1],second[0]) and
                    np.array_equal(np.concatenate([first,second[1:]]),y) and
                    np.array_equal(stats,obs) and np.array_equal(y[0],x)):
                raise AssertionError("continuation or replay")
            if not (np.all(obs[:,4]==8) and not np.any(obs[:,5]) and
                    not np.any(obs[:,7]) and np.isfinite(obs).all() and
                    timing["wall_s"]>0 and timing["device_s"]>0):
                raise AssertionError("monitor or timer")
            rhs_error = max(rel(a,b) for a,b in zip(p,ref,strict=True))
            field_error = max(rel(y[1,0],output[3]),rel(y[2,0],output[7]))
            if not (rhs_error<2.e-11 and field_error<1.e-11):
                raise AssertionError((n,cells,nu,axis,rhs_error,field_error))
            sim.graph = None
            plain,op,_ = sim.run(x,2)
            assert np.array_equal(plain,y) and np.array_equal(op,obs)
            special = x.copy()
            special[1] = 0.
            assert not np.any(sim.rhs(special)[1])
            partial,failed,_ = sim.run(special,2)
            assert np.array_equal(failed[:,5],[0.,4.,0.])
            assert not np.any(partial[:,1])
            assert np.array_equal(partial[:,[0,2]],y[:,[0,2]])
            results.append(dict(**row,rhs_max_rel=rhs_error,field_max_rel=field_error,
                                restart_exact=True,graph_exact=True,isolated_failure=True))
            print("GPU",n,cells,nu,axis,rhs_error,field_error,flush=True)
        finally:
            sim.close()
    save("validation.csv",results)


def main(cpu_only):
    root = (Path(os.environ["work"])/"kf"/"dev-first").resolve()
    if root.name!="dev-first":
        raise ValueError("unexpected validation root")
    cases,rows = cpu_check(root)
    if cpu_only:
        save("cpu_check.csv",rows)
    else:
        gpu_check(cases)
    for name in ("smag.py","symbols.py","operators.cu","reference.py","validate.py",
                 "../cuda/batch.py","../cuda/operators.cu"):
        print(name,hashlib.sha256((HERE/name).read_bytes()).hexdigest())


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-only",action="store_true",help="never import CuPy or touch a GPU")
    main(**vars(parser.parse_args()))
