"""Validated CUDA continuation at the frame boundary. No completed CPU trajectory is run."""
import os
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import hashlib
import resource
import sys
from pathlib import Path

import numpy as np
import torch

from holdout import (HERE, OUT, TMP, EXPECTED, HORIZON, REF_STEPS, WORK, array_hash, atomic,
                     average_error, configuration, encode, input_frame, load, publish, score, sha)
from solver import Grid, LES

GPU = HERE.parent/"gpu"
sys.path.insert(0,str(GPU))
from reproduce import integrate

FRAMES = (19, 12, 13, 14, 15, 16, 17, 18)
VALIDATED = "9456c1d60b465f719585a3b808a127b751d4170151a9e5afe3011f13707cabdc"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def setup():
    cert = GPU/"validation.json"
    require(sha(cert)==VALIDATED, "different GPU validation")
    v = load(cert)
    short, env = v["short"], v["environment"]
    planned = {"dns"} | {n+"_"+tag for tag in ("main","work") for n in WORK
                         if (tag,n)!=("work","ngm6")}
    require(short["frame"]==0 and short["samples"]==6 and short["status"]=="passed"
            and set(short["runs"])==planned and env["input_sha256"]==EXPECTED,
            "missing validation of one or more short paths")
    require(env["torch"]==torch.__version__ and env["cuda"]==torch.version.cuda
            and env["device"]==torch.cuda.get_device_name() and env["graph"],
            "different GPU runtime than the verified execution")
    result = configuration()
    for f,digest in env["source_sha256"].items():
        local = GPU/f if f in ("verify.py","cuda_solver.py","reproduce.py") else HERE/f
        require(sha(local)==digest, f"different solver source {f}")
    for name in ("gpu_holdout.py","../gpu/reproduce.py","../gpu/cuda_solver.py",
                 "../gpu/verify.py","../gpu/validation.json"):
        result["sources"][name]=sha(HERE/name)
    result.update(backend="cuda-graph", validation_sha256=VALIDATED,
                  validation_cpu_sha256=v["cpu_archive_sha256"], torch=torch.__version__,
                  cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
                  precision="float64/complex128", graph=True)
    return result


def experiment(path, frame, version):
    raw, info = input_frame(path,frame)
    identity = hashlib.sha256(encode([version,info]).encode()).hexdigest()
    grid = Grid(LES)
    initial = grid.project(raw)
    folder = OUT/f"frame_{frame:02d}"
    folder.mkdir(exist_ok=True)
    cached = TMP/(identity+".npy")
    marker = folder/"complete.json"
    source = folder/"input.json"
    dnsfile = folder/"dns.json"
    if source.exists():
        require(load(source)["id"]==identity, "existing frame has a different identity")
    else:
        require(not any(folder.iterdir()), "unrecognized frame data")
        publish(source, dict(info=info,id=identity,setup=version,w0_id=array_hash(initial)))
    if marker.exists():
        done = load(marker)
        require(done["id"]==identity and all(sha(folder/f)==h for f,h in done["files"].items())
                and array_hash(np.load(cached,allow_pickle=False))==done["reference_id"],
                "existing archive or local reference differs")
        print("verified complete, skipping",frame,flush=True)
        return
    files = ["input.json","dns.json"]
    if dnsfile.exists():
        dns = load(dnsfile)
        fields = np.load(cached,allow_pickle=False)
        require(dns["id"]==identity and dns["field_stack_id"]==array_hash(fields),
                "incompatible reference cache")
    else:
        dns, fields = integrate(raw,"dns",REF_STEPS,HORIZON/REF_STEPS,REF_STEPS//5,True)
        dns.update(id=identity,field_stack_id=array_hash(fields),restarts=0)
        atomic(cached,lambda f:np.save(f,fields,allow_pickle=False))
        publish(dnsfile,dns)
    require(dns["status"]=="complete" and fields.shape==(6,128,65)
            and np.array_equal(fields[0],initial), "DNS failure or different start")
    order = list(WORK)
    split = frame%len(order)
    order = order[split:]+order[:split]
    for tag in ("main","work"):
        for name in order:
            if tag=="work" and name=="ngm6":
                continue
            steps = 500 if tag=="main" else WORK[name]
            label = f"{name}_{tag}.json"
            files.append(label)
            target = folder/label
            if target.exists():
                old = load(target)
                require(old["id"]==identity and old["method"]==name and old["steps"]==steps
                        and old["ref_id"]==dns["field_stack_id"],"incompatible LES cache")
                continue
            # Same call and ordering as gpu/reproduce.py short(). The solver receives
            # only the common coarse initial coefficients and no reference fields.
            meta, values = integrate(initial,name,steps,HORIZON/steps,steps//5,True)
            require(np.array_equal(initial,values[0]), "LES start changed")
            meta.update(id=identity,ref_id=dns["field_stack_id"],budget=tag)
            for row,pred,ref in zip(meta["trace"],values,fields):
                row["error"] = score(grid,pred,ref)
            if meta["status"]=="complete":
                meta.update(average_error(grid,values,fields))
            else:
                print("INCOMPLETE",frame,label,meta["status"],flush=True)
            publish(target,meta)
    publish(marker,dict(id=identity, files={f:sha(folder/f) for f in files},
                        reference_id=dns["field_stack_id"],ngm6_work_reuses="ngm6_main",
                        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
                        backend="cuda-graph",validation_sha256=VALIDATED))
    print(f"Frame {frame} verified and archived",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dns-dir",type=Path,required=True)
    args = p.parse_args()
    path = args.dns_dir/"Case1-test.mat"
    require(sha(path)==EXPECTED,"different dataset")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,"one CUDA device required")
    OUT.mkdir(exist_ok=True)
    TMP.mkdir(parents=True,exist_ok=True)
    version = setup()
    with torch.no_grad(),torch.cuda.stream(torch.cuda.Stream()):
        for frame in FRAMES:
            require(version==setup(), "source or backend changed")
            print(f"GPU frame {frame} on {version['device']}",flush=True)
            experiment(path,frame,version)
