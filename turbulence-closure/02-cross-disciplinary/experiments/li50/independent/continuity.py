"""Read both surviving checkpoint generations and recover their even-frame observations."""
from __future__ import annotations

from panel import (load, rows, check, np, array_id, digest, steps, LI, times_real, filter_grid,
                   is_raw, match_fields)


def from_faces(uv):
    """Reconstruct continuous curl from face averages on the signed 64x64 grid using complex FFT."""
    q = np.fft.fft2(uv.astype(float),norm="forward").swapaxes(-1,-2)
    n = q.shape[-1]
    k = np.arange(n)
    k = np.where(k <= n//2,k,k-n)
    y,x = k[:,None],k[None,:]
    def value(u,normal,tangent):
        offset = (2*normal+tangent)*np.pi/n
        return u*np.exp(-1j*offset)/np.sinc(tangent/n)
    u,v = value(q[:,0],x,y),value(q[:,1],y,x)
    w = 1j*(x*v-y*u)*np.exp(-(4*np.pi/n)**2/24*(x*x+y*y))
    w[...,0,0] = w[...,n//2,:] = w[...,:,n//2] = 0.
    return w[...,:n//2+1]


def learn_state(case,z,obs,row,t):
    check(set(z.files) == {"velocities","last","steps","frames","first_bad","peak_speed2"}
          and z["steps"].shape == z["frames"].shape == ()
          and z["steps"].dtype == z["frames"].dtype == z["first_bad"].dtype == np.int32
          and z["peak_speed2"].dtype == np.float32 and int(z["steps"]) == steps(LI,t)
          and int(z["frames"]) == t and t%2 == 0 and np.array_equal(z["first_bad"],obs[:,5])
          and np.array_equal(z["peak_speed2"],obs[:,11]), "LI hidden counters")
    last,uv = z["last"],z["velocities"]
    check(last.shape == (case.count,64,33) and last.dtype == np.complex128
          and array_id(last) == row["last"] and uv.shape == (case.count,2,64,64)
          and uv.dtype == np.float32 and np.isfinite(uv).all() and not uv[obs[:,5] > 0].any(),
          "LI velocities or output")
    recomputed = from_faces(uv)
    speed2 = np.square(uv.astype(float)).sum(axis=1).mean(axis=(-2,-1))
    check(np.all(speed2 <= obs[:,11]*(1+1.e-5)), "checkpoint speed exceeds recorded peak")
    scale = np.linalg.norm(last, axis=(-2,-1))
    diff = np.linalg.norm(recomputed-last,axis=(-2,-1))
    # Relative tolerance for native float32 observations. Zero states must be exact.
    check(np.all(diff <= 5.e-5*scale), ("even checkpoint observation", t))
    return float(np.max(np.divide(diff,scale,out=np.zeros_like(diff),where=scale>0)))


def spectral_state(case,j,z,obs,row,b):
    names = {"completed","w","acc","obs"}
    if j["main"]:
        names.add("stress")
    check(set(z.files) == names and z["completed"].shape == () and int(z["completed"]) == b
          and z["obs"].dtype == np.float64 and np.array_equal(z["obs"],obs,equal_nan=True),
          (j["tag"],b,"spectral checkpoint status"))
    for key in names-{"completed","obs"}:
        x = z[key]
        expected = (case.count,64,33)
        ok = obs[:,5] == 0
        if key == "stress":
            expected = (3,*expected)
        check(x.shape == expected and x.dtype == np.complex128
              and np.isfinite(x[:,ok] if key == "stress" else x[ok]).all(),
              (j["tag"],b,key))
    w = z["w"]
    check(not w[~ok].any(), (j["tag"],b,"failed checkpoint"))
    projected = times_real(w,filter_grid(case.n)) if is_raw(j) else w
    check(array_id(projected) == row["last"], (j["tag"],b,"checkpoint field mismatch"))


def recoveries(case,jobs,folder,cache,clocks):
    """The latest .json authenticates one generation. The alternate slot has no retained digest."""
    blocks = case.chunks()
    b = 4*((len(blocks)-1)//4)
    check(b >= 4, "no checkpoint expected on this horizon")
    previous = load(cache/"resume.json")
    check(set(previous) == {"b","t","states","times"} and previous["b"] == b
          and previous["t"] == blocks[b][0] and previous["t"] % 2 == 0
          and set(previous["states"]) == set(jobs), "checkpoint generation")
    prefix = rows(folder/"times.csv")[:b*len(jobs)]
    for table,saved in zip(prefix,previous["times"],strict=True):
        check(table == {key:str(v) for key,v in saved.items()}, "different checkpoint timing prefix")
    reports = {}
    for gen in (b,b-4):
        if not gen:
            continue
        hashes = {}
        for tag,j in jobs.items():
            path = cache/f"{tag}-{gen//4%2}.npz"
            hashes[tag] = digest(path)
            if gen == b:
                check(hashes[tag] == previous["states"][tag], (tag,gen,"checkpoint checksum"))
            block = cache/f"{tag}-{gen-1:03d}.npz"
            row = clocks[tag][gen-1]
            check(digest(block) == row["reduced"], (tag,gen,"reported observation"))
            with np.load(block,allow_pickle=False) as q, np.load(path,allow_pickle=False) as z:
                if tag == "li":
                    err = learn_state(case,z,q["monitor"],row,blocks[gen][0])
                    fixed,_ = match_fields.canonical(case,q["li"],blocks[gen-1][1])
                    check(np.array_equal(fixed[-1],z["last"]), "last canonical observation")
                else:
                    spectral_state(case,j,z,q["monitor"],row,gen)
        reports[str(gen)] = dict(frame=blocks[gen][0], archived_digests=gen==b,
                                 sha256=hashes, li_face_relative=err)
    return dict(snapshot=digest(cache/"resume.json"), checked_prefix=len(prefix), generations=reports)

