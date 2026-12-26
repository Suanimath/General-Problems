"""CPU-only examination of the final two state snapshots, setup and timing continuity."""

import math
from protocol40 import c, check, clock, count, digest, load, np, old, rows

array_id = old.reserve.array_id


def observed(w,job,initial=False):
    """Apply the GPU snapshot convention componentwise, preserving signed zeros."""
    model = (job["main"] or job["baseline"])
    name = model["method"] if job["main"] else model["model"]
    if name in ("ngm4","ngm6","bare"):
        return w
    n = w.shape[-2]
    x = np.arange(n//2+1,dtype=float)
    y = np.minimum(np.arange(n),n-np.arange(n))
    q = np.add.outer(y*y,x*x)
    g = np.exp(-q*(4*math.pi/n)**2/24)
    out = np.empty_like(w)
    if initial:
        out.real, out.imag = (w.real*(1./g))*g, (w.imag*(1./g))*g
    else:
        out.real, out.imag = w.real*g, w.imag*g
    return out


def check_initial(x,jobs,clocks):
    # Input -> reconstructed solver units -> first output. Two input conventions.
    for tag,job in jobs.items():
        image = observed(x,job,initial=True)
        check(np.linalg.norm(image-x)<=1.e-14*np.linalg.norm(x)
              and array_id(image)==clocks[tag][0]["first"],("initial block identity",tag))


def state(case, job, snap, obs, row, b):
    expected = {"w","acc","obs","completed"}
    if job["main"]:
        expected.add("stress")
    check(set(snap.files)==expected and snap["completed"].shape==()
          and int(snap["completed"])==b and snap["obs"].dtype==np.float64
          and obs.shape==(case.count,24) and np.array_equal(snap["obs"],obs,equal_nan=True),
          ("checkpoint layout or monitor",job["tag"],b))
    good = obs[:,5]==0
    for field in sorted(expected-{"completed","obs"}):
        value = snap[field]
        dims = (case.count,case.n,case.n//2+1)
        if field=="stress":
            dims = (3,*dims)
        check(value.shape==dims and value.dtype==np.complex128 and
              np.isfinite(value[:,good] if field=="stress" else value[good]).all(),
              ("checkpoint array",job["tag"],b,field))
    w = snap["w"]
    check(not (w[~good].any() or w[:,0,0].any() or w[:,case.n//2].any() or w[:,:,-1].any())
          and array_id(observed(w,job))==row["last"], ("checkpoint observation",job["tag"],b))


def records(case,spec,job,records_,obs,t):
    expected = {"steps_done":4,"failed_step":5,"peak":6,"rescales":7,"min_factor":8,"capped":9,"gap":10}
    if job["main"]:
        expected.update(requests=19,max_correction=20)
    elif job["baseline"]["family"]=="sweep":
        expected.update(attempts=19,largest_excess=20)
    k,pulse = clock(job)
    early = int(count(job,pulse))
    for idx,row in enumerate(records_):
        check(all(row[key]==v for key,v in spec["ids"][idx].items())
              and all(row[key]==obs[idx,col] for key,col in expected.items()),
              ("different snapshot counters",job["tag"],idx))
        f = int(row["failed_step"])
        check(row["steps_done"]==(f or count(job,t)) and 0<=f<=count(job,t), "wrong checkpoint steps")
        if f:
            when = ((pulse*f/early) if f<=early else pulse+(f-early)/k)*case.interval
            check(math.isclose(when,row["failed_time"],rel_tol=1.e-13), "wrong snapshot failure time")
        else:
            check(row["failed_time"] is None, "false snapshot failure")


def recovery(case,folder,cache,spec,jobs,clocks):
    blocks = case.chunks()
    b = (len(blocks)-1)//4*4
    check(b>=4, "no snapshots in this schedule")
    latest = load(cache/"resume.json")
    t = blocks[b][0]
    check(set(latest)=={"b","t","times","records","states"} and latest["b"]==b
          and latest["t"]==t and set(latest["states"])==set(jobs), "recovery generation")
    times = rows(folder/"times.csv")[:b*len(jobs)]
    for actual,stamped in zip(times,latest["times"],strict=True):
        check(actual=={k:str(v) for k,v in stamped.items()}, "checkpoint timing prefix")
    labels = [x["tag"] for x in times[-len(jobs):]]
    recorded = latest["records"]
    check([a["tag"] for a in recorded]==[x for x in labels for _ in case.ids],
          "checkpoint record order")
    checks = {}
    for gen in (b,b-4):
        if gen==0:
            continue
        hashes = {}
        for tag,job in jobs.items():
            path = cache/f"{tag}-{gen//4%2}.npz"
            hashes[tag] = digest(path)
            if gen==b:
                check(latest["states"][tag]==hashes[tag],("resume state checksum",tag))
            point = cache/f"{tag}-{gen-1:03}.npz"
            row = clocks[tag][gen-1]
            check(digest(point)==row["reduced"],("altered forecast block",tag,gen))
            with np.load(point,allow_pickle=False) as data,np.load(path,allow_pickle=False) as snap:
                obs = data["monitor"]
                state(case,job,snap,obs,row,gen)
                if gen==b:
                    records(case,spec,job,[a for a in recorded if a["tag"]==tag],obs,t)
        checks[str(gen)] = dict(frame=blocks[gen][0],state_sha256=hashes,manifest_retained=gen==b)
    return dict(prefix=len(times),latest_records=len(recorded),generations=checks,
                manifest=digest(cache/"resume.json"))


def restart_times(case,folder,jobs):
    receipt = load(folder/"complete.json")
    paths = sorted(k for k in receipt["data"] if k.startswith("resume-"))
    check(type(receipt["resumed"]) is bool and (receipt["resumed"] or not paths)
          and 0<receipt["elapsed_s"]<math.inf,"inconsistent setup receipt")
    original = rows(folder/"setup.csv")
    extra = {}
    for f in paths:
        b = int(f[7:-4])
        check(0<=b<len(case.chunks()) and b%4==0 and f==f"resume-{b}.csv", "invalid resume point")
        new = rows(folder/f)
        for a,x in zip(original,new,strict=True):
            check(all(a[k]==x[k] for k in ("tag","k","pulse","steps","fft_units","buffer_bytes"))
                  and 0<float(x["setup_s"])<1.e4,("different restart configuration",f))
        extra[f] = math.fsum(float(t["setup_s"]) for t in new)
    check([x["tag"] for x in original]==list(jobs),"restart panel")
    return extra
