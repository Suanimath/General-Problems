"""Numerical cross-checks only. Only validation trajectory 0 may be used."""
import csv
import hashlib
import os
from pathlib import Path

import numpy as np
from scipy import fft

from reference import Reference, analytic_check, lift, restrict

HERE = Path(__file__).resolve().parent
H = 570*(2*np.pi/256)*.5/7
DT, STEPS = H/190, 8
CONDITIONS = [(32,2.,.001,1), (64,2.,.001,1),
              (64,3.,.001,1), (32,2.,.00005,0)]


def inputs(root, n, cells):
    """Three single frames from the already fetched validation prefix."""
    fields = []
    k = np.fft.fftfreq(n, d=1/n)
    q = k[:,None]**2+k[None,:n//2+1]**2
    g = np.exp(-q*(cells*2*np.pi/n)**2/24)
    for t in (250,32,0):
        path = root/f"frames-{4*(t//4):03d}.raw"
        if path.resolve().parent != root or path.stat().st_size != 4*256**2*4:
            raise ValueError("expected four-frame validation chunks")
        a = np.fromfile(path,dtype="<f4",count=256**2,offset=(t%4)*256**2*4)
        w = fft.fft2(a.reshape(256,256).T.astype(float),norm="forward",workers=1)
        fields.append(g*restrict(w,n))
    return np.ascontiguousarray(fields)


def rel(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def cpu_cases(root, scale_invariant):
    analytic_check()
    cases = []
    for n, cells, nu, axis in CONDITIONS:
        x = inputs(root,n,cells)
        for model in ("dynamic", "sdmm2"):
            ref = Reference(n,model,cells,nu,axis,scale_invariant)
            initial, c0, end = ref.predict(x[0],STEPS,DT)
            r, c = [initial], [c0]
            for w in x[1:]:
                p, coeff = ref.nonlinear(lift(w))
                r.append(restrict(p,n))
                c.append(coeff)
            cases.append((n,cells,nu,axis,model,scale_invariant,x,np.array(r),np.array(c),end))
    print("CPU checks ready", len(cases), flush=True)
    return cases


def gpu_check(cases):
    from dynamic import Dynamic, work
    rows = []
    for n,cells,nu,axis,model,scale_invariant,x,r,c,end in cases:
        solver = Dynamic(n,model,len(x),4,interval=4*DT,cells=cells,nu=nu,axis=axis,
                         scale_invariant=scale_invariant)
        try:
            p = solver.rhs(x)
            coeff = solver.obs.get()[:,17:19]
            first, _, _ = solver.run(x,1)
            last, obs, _ = solver.run(None,1)
            all_steps, o, timing = solver.run(x,2)
            if not (np.array_equal(first[-1],last[0]) and
                    np.array_equal(np.concatenate([first,last[1:]]),all_steps) and
                    np.array_equal(obs,o) and np.array_equal(all_steps[0],x)):
                raise AssertionError("restart, graph capture or repeated run mismatch")
            if (not np.all(obs[:,4] == STEPS) or np.any(obs[:,5]) or
                    np.any(obs[:,7]) or np.any(obs[:,19:21]) or
                    not np.isfinite(obs).all() or
                    not all(timing[k]>0 for k in ("wall_s","device_s"))):
                raise AssertionError("step count, failure, degeneracy or timer error")
            # Test the same arithmetic without CUDA graphs.
            solver.graph = None
            ordinary, oo, _ = solver.run(x,2)
            assert np.array_equal(ordinary,all_steps) and np.array_equal(oo,o)
            rhs_error = max(rel(value, expected) for value,expected in zip(p,r))
            a_error = float(np.max(abs(coeff[:,1]-c[:,1])))
            b_error = float(np.max(abs(coeff[:,0]-c[:,0])))
            end_error = rel(all_steps[-1,0],end)
            if (not rhs_error < 2.e-11 or not end_error < 1.e-11 or
                    not np.allclose(coeff,c,rtol=3.e-10,atol=5.e-16)):
                raise AssertionError((model,n,rhs_error,end_error,coeff,c))
            # A zero field has zero Germano columns. Forcing then makes the
            # inherited 100x-initial-energy check fail only for this member.
            zero = np.zeros_like(x)
            assert not np.any(solver.rhs(zero))
            z = solver.obs.get()
            assert np.all(z[:,19] == 1.) and np.all(z[:,20] == (model=="sdmm2"))
            assert not np.any(z[:,17:19])
            special = x.copy()
            special[1] = 0.
            states, ospecial, _ = solver.run(special,2)
            assert np.array_equal(ospecial[:,5], [0.,4.,0.])
            assert not np.any(states[:,1])
            assert np.array_equal(states[:,[0,2]],all_steps[:,[0,2]])
            rows.append(dict(n=n,cells=cells,nu=nu,axis=axis,model=model,
                             scale_invariant=scale_invariant,
                             initial_frames="250 32 0",steps=STEPS,
                             fft_per_step=int(work(model,n)),rhs_max_rel=rhs_error,
                             coeff_b_max_abs=b_error,coeff_a_max_abs=a_error,
                             field_250_rel=end_error,b_250=c[0,0],a_250=c[0,1],
                             restart_equal=True,graph_equal=True,isolated_failure=True))
            print(model,n,cells,axis,scale_invariant,"rhs",rhs_error,"field",end_error,flush=True)
        finally:
            solver.close()
    return rows


def check():
    root = (Path(os.environ["work"])/"kf"/"dev-first").resolve()
    if root.name != "dev-first":
        raise ValueError("unexpected validation root")
    rows = gpu_check(cpu_cases(root,True)+cpu_cases(root,False))
    with (HERE/"validation.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for name in ("dynamic.py","operators.cu","reference.py","validate.py",
                 "../cuda/batch.py","../cuda/operators.cu"):
        print(name,hashlib.sha256((HERE/name).read_bytes()).hexdigest())


if __name__ == "__main__":
    check()
