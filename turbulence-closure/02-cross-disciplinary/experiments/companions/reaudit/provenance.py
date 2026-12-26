"""Preconditions, source chain and model receipts for the dual architecture deployment."""
from hashlib import sha256
import os
from invoice import (EXP, ROOT, CASE, SEED, NET, FFT, MAC, CONV, HASH, CONTRACT, LI_DT,
                     prior, variant, restarts, configuration, kernels, load, check, np, digest,
                     hash_text, close, observations)

LOCK = ROOT/"locked/next50.json"
PROOFS = ("cpu32.json","gpu32.json","oracle-host.json","oracle-device.json")
SAMPLES = "1bdb430f26304566c8ff5b39a356117f699aa6cb578aadd960ed118f5dadb407"
TABLES = set(observations.KEYS)|{"velocity","native","amortized"}
POSITIONS = {
    "lc": (751291,749680,((343,653),(5402,5706),(153303,153607),(301204,301508),
           (449105,449409),(597006,597310),(744907,744960))),
    "epd": (2197724,2195367,((345,655),(5426,5730),(153351,153655),(301276,301580),
            (449201,449505),(597128,597432),(745055,745359),(892980,893284),
            (1040907,1041211),(1188834,1189138),(1336759,1337063),(1484686,1484990),
            (1632613,1632917),(1780514,1780818),(2190561,2190614)))
}


def read_numeric(tag,raw,manifest):
    """Only read fixed byte ranges in known SHA-pinned files. No pickle interpreter."""
    size,dt,offsets = POSITIONS[tag]
    check(len(raw)==size and sha256(raw).hexdigest()==HASH[tag], (tag,"external bytes"))
    check(raw[dt:dt+2]==b"C\x08" and np.frombuffer(raw,"<f8",count=1,offset=dt+2)[0]==LI_DT
          and raw[-8:-7]==b"J" and int.from_bytes(raw[-7:-3],"little")==500000,
          (tag,"training step or native dt"))
    check(len(manifest)==2*CONV[tag], (tag,"parameter count"))
    scalars = 0
    for i,(shape,pair) in enumerate(zip(kernels(tag),offsets,strict=True)):
        for j,(at,dims) in enumerate(zip(pair,(shape[-1:],shape),strict=True)):
            n = int(np.prod(dims))
            width = 1 if n*4<256 else 4
            start = at+1+width
            v = np.frombuffer(raw,"<f4",count=n,offset=start)
            m = manifest[2*i+j]
            check(raw[at:at+1]==(b"C" if width==1 else b"B") and
                  int.from_bytes(raw[at+1:start],"little")==n*4 and np.isfinite(v).all()
                  and m["shape"]==dims and m["dtype"]=="<f4" and m["name"].endswith(("/b","/w")[j])
                  and sha256(v.tobytes()).hexdigest()==m["sha256"], (tag,i,j,"numeric tensor"))
            scalars += n
    return dict(sha256=HASH[tag],layers=CONV[tag],scalars=scalars,step=LI_DT,mac=MAC[tag])


def learned(work,weights):
    manifest = load(ROOT/"manifest.json")
    check(set(weights)==set(manifest)==set(NET), "checkpoint names")
    results = {}
    for t in NET:
        p = work/"auxlearn"/(t.upper()+"_ckpt.pkl")
        check(weights[t]==manifest[t]["params"] and p.stat().st_size==POSITIONS[t][0],
              (t,"manifest or size"))
        results[t] = read_numeric(t,p.read_bytes(),weights[t])
    return results


def graph(tag,obj,runtime):
    ft = FFT[tag]//2
    check((obj["backend"],obj["jax"],obj["bits"],obj["precision"])==(runtime,"0.10.0",32,"highest")
          and (obj["conv"],obj["fft"],obj["ifft"],obj["graph_mac"])==(CONV[tag],ft,ft,MAC[tag])
          and hash_text(obj["lowered"]) and hash_text(obj["compiled"]), (runtime,tag,"JAX graph"))


def short_overhead(test):
    check(0<=test["relative"]<=5.e-5, "disabled diagnostic state drift")
    expected = [(1,True),(1,False),(2,False),(2,True),(3,True),(3,False)]
    for r,(n,active) in zip(test["rows"],expected,strict=True):
        check(r["t"]==n and r["diagnostics"] is active and hash_text(r["sha"])
              and r["hit"]==0 and r["transfer_s"]==r["transfer_device_s"]==0
              and all(0<float(r[k])<1.e5 for k in ("wall_s","device_s")), "paired pilot")
    return {key:sum(r[key] for r in test["rows"] if r["diagnostics"])/
                sum(r[key] for r in test["rows"] if not r["diagnostics"])
            for key in ("wall_s","device_s")}


def errors(vals,n,limit):
    a = np.asarray(vals)
    return a.shape==(n,) and np.all((a>=0)&(a<limit))


def proofs(case,run,base):
    val = ROOT/"validation"
    cpu,gpu,host,device = [load(val/n) for n in PROOFS]
    hw = prior.accelerator(run["hardware"])
    names = ("objects.py","bindings.py","manifest.json","native.py","calibrate.py","REGISTER.md")
    check(gpu["inputs"]=={k:CONTRACT["companions/"+k] for k in names}
          and prior.accelerator(gpu["gpu"])==hw and gpu["batch"]==case.count and gpu["step"]==LI_DT
          and gpu["cpu"]==digest(val/"cpu32.json") and run["hardware"]["precision"]==
              dict(lc="float32",epd="float32",spectral="float64"), "mismatched preflight and runtime")
    check(all(set(c)==set(NET) for c in (cpu,gpu["checks"],run["networks"],gpu["overhead"],
              host["observations"],device["observations"])), "incomplete network proofs")
    result = {}
    for t in NET:
        graph(t,run["networks"][t],"gpu")
        for q,o,runtime in ((cpu[t],host,"cpu"),(gpu["checks"][t],device,"gpu")):
            graph(t,q,runtime)
            check(hash_text(q["output"]) and q["restart"] is True and q["steps"]==285
                  and q["raw"]==HASH[t] and 0<q["speed"]<=4.e5 and
                  np.isclose(14*np.sqrt(q["speed"]),q["peak"],rtol=3.e-6,atol=1.e-8)
                  and np.shape(q["sample"])==(2,4) and np.isfinite(q["sample"]).all(), (t,"pilot"))
            a = o["observations"][t]
            graph(t,dict(**a["graph"],**o["backend"]),runtime)
            check(o["oracle"]==CONTRACT["companions/independent/oracle.py"] and o["samples"]==SAMPLES
                  and hash_text(a["ref"]) and a["ref"]==host["observations"][t]["ref"]
                  and hash_text(a["output"]) and errors(a["relative"],4,8.e-6)
                  and errors(a["increment_relative"],4,2.e-4)
                  and np.shape(a["diagnostics"])==(4,4) and np.isfinite(a["diagnostics"]).all(),
                  (t,runtime,"single-step oracle"))
        pair = gpu["checks"][t]["consistency"]
        check(errors(pair,2,5.e-5) and 0<=cpu[t]["agreement"]<8.e-6, (t,"CPU/GPU continuation"))
        result[t] = dict(step_max=max(device["observations"][t]["relative"]),
                         two_frame_max=max(pair),short_diagnostic_ratio=short_overhead(gpu["overhead"][t]),
                         oracle_reference=host["observations"][t]["ref"])
    return dict(runtime=hw,networks=result,prior=base)


# Predecessor calibration and graph gates apply. LI itself was not deployed in this cohort.
parent_gates = variant(prior.gates,{
    'dict(li="float32",spectral="float64")':'dict(lc="float32",epd="float32",spectral="float64")',
    '    graph(run["li"], True)\n':'',
    'graph_lowered_match=probe["info"]["lowered"] == run["li"]["lowered"],':'',
    'graph_compiled_match=probe["info"]["compiled"] == run["li"]["compiled"]':'deployed_li=False'})


def sealed(folder):
    marker = prior.seal(folder)
    check(all((folder/(k+".csv")).is_file() for k in TABLES), "incomplete scoring")
    for a,b in (("statistics.npz","statistics.sha256"),("velocity.csv","velocity.sha256")):
        check(digest(folder/a)==(folder/b).read_text().split()[0], ("published archive",a))
    return marker


def inspect(work,folder,starts,pinned,parent,cascade):
    for f,h in ((LOCK,pinned),(prior.LOCK,parent),(prior.PARENT,cascade)):
        check(hash_text(h) and digest(f)==h, ("predeclared lock",f))
    marker = sealed(folder)
    run,cfg,previous,ancestor = map(load,(folder/"run.json",LOCK,prior.LOCK,prior.PARENT))
    check(previous==prior.configuration(CASE,ancestor,cascade,prior.CONTRACT["li50/REGISTER.md"])
          and cfg==configuration(CASE,previous,parent)==run["config"] and run["seed"]==SEED
          and run["step_duration"]==CASE.interval and close(CASE.interval,142.5*LI_DT),
          "reconstructed parameter chain")
    code = prior.sources(run)
    required = {**CONTRACT,"companions/locked/next50.json":pinned}
    for n in PROOFS:
        rel = "companions/validation/"+n
        required[rel] = digest(EXP/rel)
    for rel,h in required.items():
        check(code.get(os.path.relpath(EXP/rel,EXP/"transport"))==h, ("deployment source",rel))
    jobs = {j["tag"]:j for j in cfg["jobs"]}
    earlier = parent_gates(CASE,{j["tag"]:j for j in previous["jobs"]},parent,run,
                           load(prior.ROOT/"validation/checks.json"),load(EXP/"match/validation/cpu32.json"))
    info = dict(lock=pinned,parent=parent,cascade=cascade,seal=digest(folder/"complete.json"),
                resumed=marker["resumed"],elapsed_s=marker["elapsed_s"],source=run["source"],
                code_count=len(code),input=run["input"],prepare_s=run["prepare_s"],
                compile_s=run["spectral_compile_s"],pilot=proofs(CASE,run,earlier),
                gates={n:required["companions/validation/"+n] for n in PROOFS},
                learned=learned(work,run["weights"]),development=prior.registration(work,ancestor,run,code),
                restarts=restarts(CASE,jobs,folder,marker),**prior.inputs(CASE,run,starts,cascade))
    return run,cfg,jobs,info,code
