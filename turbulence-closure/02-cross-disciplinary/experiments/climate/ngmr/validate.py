"""Validation-only checks for the FP64 NGMR port. No benchmark input path."""
import csv
import hashlib
import os
from pathlib import Path

import numpy as np
from scipy import fft

from reference import Reference, analytic_check, crop

HERE = Path(__file__).resolve().parent
DT = 570*(2*np.pi/256)*.5/7/190
CONDITIONS = ((32,2.,.001,1), (64,2.,.001,1), (64,3.,.001,1), (32,2.,5.e-5,0))


def validation_inputs(root,n,cells):
    k = np.fft.fftfreq(n,d=1/n)
    g = np.exp(-(k[:,None]**2+k[None,:n//2+1]**2)*(cells*2*np.pi/n)**2/24)
    fields = []
    for t in (250,32,0):
        path = root/f"frames-{4*(t//4):03d}.raw"
        if path.resolve().parent != root or path.stat().st_size != 4*256**2*4:
            raise ValueError("expected a four-frame validation chunk")
        a = np.fromfile(path,dtype="<f4",count=256**2,offset=(t%4)*256**2*4)
        spectrum = fft.fft2(a.reshape(256,256).T.astype(float),norm="forward",workers=1)
        spectrum[0,0] = 0.
        fields.append(g*crop(spectrum,n))
    return np.ascontiguousarray(fields)


def rel(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def cpu_checks(root):
    analytic_check()
    cases = []
    for n,cells,nu,axis in CONDITIONS:
        x = validation_inputs(root,n,cells)
        ref = Reference(n,cells,nu,axis)
        probes = [ref.probe(ref.initial(z)) for z in x]
        steps, end_probe = ref.predict(x[0],8,DT)
        cases.append((n,cells,nu,axis,x,probes,steps,end_probe))
    print("CPU reference checks done",len(cases),flush=True)
    return cases


def check_gpu(cases):
    from ngmr import NGMR,work
    rows = []
    for n,cells,nu,axis,x,probes,steps,end in cases:
        sim = NGMR(n,"ngmr",len(x),4,interval=4*DT,cells=cells,nu=nu,axis=axis)
        try:
            p = sim.rhs(x)
            assert not np.any(sim.memory())
            with sim.stream:
                source = sim.stress_probe.get()
                coeff = sim.hyper.get()
            initial_rhs = max(rel(w,ref[0]) for w,ref in zip(p,probes))
            initial_source = max(rel(s,ref[1]) for s,ref in zip(source,probes))
            initial_eta = max(rel(c,ref[2]) for c,ref in zip(coeff,probes))
            assert not np.any(coeff[:,0])

            # Check a genuine continuation, both hidden variables and their means.
            first,_,_ = sim.run(x,1)
            r4 = sim.memory()
            assert np.all(np.linalg.norm(r4[:,:,0,0],axis=1)>0.)
            second,stats,_ = sim.run(None,1)
            r8 = sim.memory()
            q,t,eta = sim.inspect()
            assert np.all(eta>0.) and np.array_equal(r8,sim.memory())
            end_rhs = rel(q[0],end[0])
            end_r_rhs = rel(t[0],end[1])
            end_eta = float(np.max(abs(eta[0]/end[2]-1.)))
            omega = max(rel(first[-1,0],steps[3][0]),rel(second[-1,0],steps[7][0]))
            memory = max(rel(r4[0],steps[3][1]),rel(r8[0],steps[7][1]))
            mean = rel(r8[0,:,0,0],steps[7][1][:,0,0])
            errors = [initial_rhs,initial_source,initial_eta,end_rhs,end_r_rhs,
                      end_eta,omega,memory,mean]
            if not np.all(np.array(errors)<2.e-11):
                raise ArithmeticError((n,cells,nu,axis,errors))
            # Restart at the same visible field but without R. This must differ.
            reset,_,_ = sim.run(first[-1].copy(),1)
            lost = rel(reset[-1,0],second[-1,0])
            if not lost>1.e-12:
                raise AssertionError("reset did not affect the forecast")
            all_steps,o,timing = sim.run(x,2)
            assert np.array_equal(first[-1],second[0])
            assert np.array_equal(np.concatenate([first,second[1:]]),all_steps)
            assert np.array_equal(sim.memory(),r8) and np.array_equal(o,stats)
            assert np.array_equal(all_steps[0],x)
            assert np.all(o[:,4]==8) and not np.any(o[:,5]) and not np.any(o[:,7])
            assert np.isfinite(o).all() and np.all(o[:,17:19]>0.)
            assert timing["wall_s"]>0 and timing["device_s"]>0
            sim.graph = None
            ordinary,osim,_ = sim.run(x,2)
            assert np.array_equal(ordinary,all_steps) and np.array_equal(osim,o)
            assert np.array_equal(sim.memory(),r8)

            # Forcing applied to a zero member trips the original 100x energy
            # rule at the first archive. Both stored components must be cleared.
            special = x.copy()
            special[1] = 0.
            partial,failed,_ = sim.run(special,2)
            stress = sim.memory()
            assert np.array_equal(failed[:,5],[0.,4.,0.])
            assert not np.any(partial[:,1]) and not np.any(stress[1])
            assert np.array_equal(partial[:,[0,2]],all_steps[:,[0,2]])
            assert np.array_equal(stress[[0,2]],r8[[0,2]])
            rows.append(dict(n=n,cells=cells,nu=nu,axis=axis,method="ngmr",
                             frames="250 32 0",steps=8,fft_per_step=int(work("ngmr",n)),
                             initial_w_rhs=initial_rhs,initial_R_rhs=initial_source,
                             initial_eta=initial_eta,final_w_rhs=end_rhs,final_R_rhs=end_r_rhs,
                             final_eta=end_eta,w_field=omega,R_field=memory,R_mean=mean,
                             reset_relative_change=lost,restart_exact=True,
                             graph_exact=True,isolated_failure=True))
            print(n,cells,nu,"w",omega,"R",memory,"mean",mean,"reset",lost,flush=True)
        finally:
            sim.close()
    return rows


def check():
    root = (Path(os.environ["work"])/"kf"/"dev-first").resolve()
    if root.name!="dev-first":
        raise ValueError("unexpected validation root")
    rows = check_gpu(cpu_checks(root))
    with (HERE/"validation.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for name in ("ngmr.py","operators.cu","reference.py","validate.py",
                 "../cuda/batch.py","../cuda/operators.cu"):
        print(name,hashlib.sha256((HERE/name).read_bytes()).hexdigest())


if __name__ == "__main__":
    check()
