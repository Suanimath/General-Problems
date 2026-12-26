"""Training-only symmetry diagnostic. Reads existing frame-0 pilot caches."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

from holdout import prediction, score, average_error, array_hash
from run import CACHE, OUT, save_rows
from solver import LES, Grid, Operator, ft, inv, truncate


def phase(g, j):
    return np.exp((2j*np.pi*j/LES)*g.y)


def distance(g, test, truth):
    v = test-truth
    return np.sqrt(g.dot(v,v)/g.dot(truth,truth))


def nonlinear(g, w, method):
    op = Operator(g, method)
    a,s = op(w)
    result = {"total":a+s, "closure":s}
    if method == "band":
        r = op.ring
        u,v = Operator(g, "visible")(w)
        result.update(added=a+s-u-v, ring=1.5*r.extension(w/g.g))
    return result


def differences(first, target):
    g, h = Grid(LES), Grid(136)
    return {name:distance(h if name=="ring" else g, first[name], target[name])
            for name in target}


def shifts(w):
    g = Grid(LES, backend="fftw")
    records = []
    for method in ("band","ngm4","ngm6","visible"):
        ref = nonlinear(g, w, method)
        for j in range(1,17):
            test = nonlinear(g, w*phase(g,j), method)
            for key in test:
                test[key] *= phase(Grid(136) if key=="ring" else g,-j)
            d = differences(test,ref)
            if method != "band" or j==16:
                assert max(d.values()) < 1e-11
            records.append(dict(method=method,j=j,**d))
    return records


def quadrature(w, m):
    """Change only rational-map quadrature. Keep the final 200^2 products fixed."""
    g = Grid(LES)
    op = Operator(g,"band")
    r = op.ring
    raw = w/g.g
    a = inv(truncate(r.riesz*raw, m))
    power = a[0]**2+a[1]**2
    scale = (1/16)*power.mean()
    h = scale/(power+scale)
    # Transform components separately to limit working memory.
    f = np.stack([truncate(ft(comp*h), r.ext.n) for comp in a])
    z = 1.5*np.sum(r.back*f,axis=0)/(h*h).mean()
    mag = g.sqweights*abs(raw)**2
    r.mu = r.coefficient(mag)
    a1 = r.pe.evaluate(truncate(raw, r.ext.n)+z)[0]
    a2 = r.pe.evaluate(truncate(raw*r.vfactor, r.ext.n))[0]
    corrected = r.correction(raw, mag, truncate(a1+r.mu*a2, g.n))
    total = g.g*corrected
    resolved, s = Operator(g, "visible")(w)
    return {"total":total, "closure":total-resolved, "added":total-resolved-s, "ring":z}


def convergence(w):
    ref = quadrature(w,1200)
    records = []
    for m in (200,256,400,600,800,1200):
        entry = quadrature(w,m)
        if m == 200:
            assert max(differences(entry, nonlinear(Grid(LES),w,"band")).values())<1e-11
        records.append(dict(m=m, reference=1200, **differences(entry,ref)))
    return records


def read(label):
    with np.load(CACHE/(label+".npz"),allow_pickle=False) as z:
        return z["fields"][:6]


def advance(reference):
    records = []
    g = Grid(LES)
    for method, js in (("band",(0,1,8,16)),("visible",(0,8))):
        baseline = read(method+"_main")
        np.testing.assert_array_equal(baseline[0],reference[0])
        for j in js:
            trial, expected = reference*phase(g,j), baseline*phase(g,j)
            cpu = 0.
            if j:
                meta, states = prediction(trial[0],method,500)
                assert meta["status"]=="complete"
                cpu = meta["cpu_s"]
            else:
                states = baseline
            err = score(g,states[-1],trial[-1])
            diff = score(g,states[-1],expected[-1])
            if method != "band" or j==16:
                assert diff["vorticity"] < 1e-11
            records.append(dict(method=method, j=j, **average_error(g,states,trial),
                                velocity=err["velocity"], vorticity=err["vorticity"],
                                defect_velocity=diff["velocity"],defect_vorticity=diff["vorticity"],
                                train_reference_id=array_hash(reference), extra_cpu_s=cpu))
    return records


if __name__ == "__main__":
    reference = read("dns_ref1024long")
    assert reference.shape == (6,128,65)
    save_rows(OUT/"shift_operators.csv", shifts(reference[0]))
    save_rows(OUT/"shift_quadrature.csv", convergence(reference[0]))
    save_rows(OUT/"shift_rollout.csv", advance(reference))
