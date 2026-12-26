"""Metadata, training, calibration, input, and checkpoint provenance. No JAX or CuPy."""
from dataclasses import asdict
from hashlib import sha256
import math
import os
import re

from panel import (EXP, ROOT, HERE, FIRST, CASE, TAGS, LI, LI_DT, LI_SHA, MAC, pinned, check,
                   close, steps, digest, load, rows, hash_text, np, array_id, counter, tail, certify,
                   bind, schedule, native)

LOCK = ROOT/"locked/next50.json"
PARENT = EXP/"cascade/locked/next50.json"
CONTRACT = pinned("contract.sha256")
ADDED = ("li50/validation/checks.json","li50/validation/spectral.csv","li50/locked/next50.json",
         "cascade/locked/next50.json","match/validation/cpu32.json","match/validation/gpu32.json",
         "learned/tensors.json")


def configuration(case, full, parent_hash, registration):
    previous = {v["tag"]: v for v in full["jobs"]}
    chosen = [LI] + [previous[tag] for tag in TAGS[1:]]
    n = int(steps(LI, case.horizon))
    return dict(group=asdict(case), seed=native.SEED, primary="ladder", reference="li", jobs=chosen,
                comparators=[t for t in TAGS if t != "ladder"], detail=list(TAGS),
                learned_file=LI_SHA, learned_step=LI_DT, nominal_mac=MAC, mac_total=MAC*case.count*n,
                learned_steps=n, precision=32, parent=parent_hash, selection=full["choice"],
                registration=registration, first_seed=FIRST)


def seal(folder):
    marker = load(folder/"complete.json")
    basic = {"setup.csv","tracks.csv","run.json","times.csv"}
    check(basic <= set(marker["data"]) and 0 < marker["elapsed_s"] < math.inf
          and type(marker["resumed"]) is bool, "incomplete deployment seal")
    for name, value in marker["data"].items():
        check(name in basic or re.fullmatch(r"resume-[0-9]+\.csv", name), "unknown sealed file")
        check(digest(folder/name) == value, ("deployment changed", name))
    check({p.name for p in folder.glob("resume-*.csv")} == set(marker["data"])-basic,
          "unsealed restart receipt")
    # The score tables must exist before raw access. Do not read their values here.
    check(all((folder/f).is_file() for f in
          ("reference.csv","reference_inputs.sha256","statistics.npz","statistics.sha256",
           "amortized.csv","decision.csv","survival.csv","frontier.csv","even_pairs.csv")),
          "unscored group")
    return marker


def restarts(case, jobs, folder, marker):
    setup = rows(folder/"setup.csv")
    static = ("tag","k","pulse","steps","fft_units","buffer_bytes")
    records = {}
    for key in sorted(marker["data"]):
        if not key.startswith("resume-"):
            continue
        b = int(key[7:-4])
        check(0 <= b < len(case.chunks()) and b % 4 == 0 and key == f"resume-{b}.csv",
              "invalid restart boundary")
        restart = rows(folder/key)
        for a,r in zip(setup,restart,strict=True):
            check(all(a[j] == r[j] for j in static) and 0 < float(r["setup_s"]) < 1.e5
                  and (0 < float(r["compile_s"]) <= float(r["setup_s"]) if r["tag"] == "li"
                       else not r["compile_s"]), ("restart differs", b))
        check([r["tag"] for r in restart] == list(jobs), "restart size")
        records[key] = {r["tag"]: float(r["setup_s"]) for r in restart}
    check(not records or marker["resumed"], "unacknowledged restart")
    return records


def learned(work, manifest):
    """Read a whitelisted binary as bytes only. No pickle disassembly or model execution."""
    path = work/"learned/LI_ckpt.pkl"
    check(path.stat().st_size == 1_023_279, "wrong external model length")
    buf = path.read_bytes()
    check(sha256(buf).hexdigest() == LI_SHA, "wrong external model")
    positions = ((362,672),(5440,5744),(153360,153664),(301280,301584),(449200,449504),
                 (597120,597424),(745040,745568))
    check(len(manifest) == 14, "learned layer count")
    scalars = 0
    weights = 0
    for i,pair in enumerate(positions):
        a,b = (2 if i == 0 else 64), (120 if i == 6 else 64)
        for j,(position,shape) in enumerate(zip(pair,([b],[3,3,a,b]),strict=True)):
            record = manifest[2*i+j]
            size = 4*math.prod(shape)
            check(buf[position] == 66 and int.from_bytes(buf[position+1:position+5],"little") == size
                  and record["shape"] == shape and record["dtype"] == "<f4"
                  and record["sha256"] == array_id(np.frombuffer(buf, count=size, dtype="u1",
                                                                 offset=position+5)),
                  ("learned parameter", i, j))
            scalars += size//4
            weights += j*size//4
    check(64**2*weights == MAC and buf[1022160:1022162] == bytes([67,8]) and
          np.frombuffer(buf,dtype="<f8",count=1,offset=1022162)[0] == LI_DT,
          "wrong count or model step")
    return dict(sha256=LI_SHA, scalars=scalars, kernel_weights=weights)


def graph(q, gpu):
    check((q["conv"],q["fft"],q["ifft"],q["graph_mac"],q["bits"],q["jax"],q["backend"]) ==
          (7,3,3,MAC,32,"0.10.0","gpu" if gpu else "cpu")
          and (not gpu or q["precision"] == "highest")
          and hash_text(q["compiled"]) and hash_text(q["lowered"]), "compiled LI metadata")


def accelerator(hw):
    check(hw["shared"] is True and hw["cuda"]//1000 == 13 and hw["cufft"]//1000 == 12
          and "4500" in hw["device"], "GPU family or runtime")
    return {k:hw[k] for k in ("device","capacity","driver","cuda","cufft","cupy","numpy","python")}


def gates(case, jobs, cfg_hash, run, proof, cpu):
    probe = proof["probe"]
    hw = accelerator(run["hardware"])
    check(accelerator(proof["device_info"]) == hw and
          run["hardware"]["precision"] == dict(li="float32",spectral="float64"),
          "validation differs from runtime")
    for q in (proof, cpu):
        graph(q, q is proof)
        check(q["steps"] == 285 and q["model"] == LI_SHA and q["restart"] is True
              and hash_text(q["field"]) and 0 < q["peak"] < 1.e8
              and close(q["bound"], 14*math.sqrt(q["peak"])), "odd/even continuation pilot")
    graph(run["li"], True)
    graph(probe["info"], True)
    check(probe["batch"] == proof["batch"] == case.count and proof["parent"] == cfg_hash
          and len(proof["relative"]) == 2 and all(0 <= x < 5.e-5 for x in proof["relative"])
          and len(probe["probes"]) == 3 and hash_text(proof["baseline_binary"])
          and 0 < probe["setup"]["compile_s"] <= probe["setup"]["setup_s"] < 1.e5,
          "preflight size, lock or accuracy")
    for i,r in enumerate(probe["probes"],1):
        check((r["t"],r["steps"]) == (i, int(steps(LI,i))) and hash_text(r["field"])
              and 0 <= r["max_roundoff"] <= 5.e-5
              and all(0 < r[k] < 1.e5 for k in ("wall_s","device_s"))
              and r["transfer_s"] == r["transfer_device_s"] == 0, "LI preflight clocks")
    path = ROOT/"validation/spectral.csv"
    check(proof["input"] == digest(EXP/"match/validation/cpu32.json")
          and digest(path) == proof["solver"], "changed pilot")
    spectral = rows(path)
    expected = []
    for t,j in jobs.items():
        if t == "li":
            continue
        if j["main"]:
            for key in ("early","main"):
                model = j[key]
                expected.extend((t,model["method"],model["k"],i,12) for i in (0,1))
        else:
            check(t == "band", "unexpected uncompressed pilot")
            expected.extend((t,t,schedule(j)[0],i,schedule(j)[0]) for i in (0,1))
    seeds = {}
    for a, val in zip(spectral,expected,strict=True):
        check((a["tag"],a["solver"],int(a["k"]),int(a["member"]),int(a["steps"])) == val
              and 0 <= float(a["relative"]) < 1.e-10 and hash_text(a["input"])
              and seeds.setdefault(val[3],a["input"]) == a["input"], ("preflight row",val))
    check(proof["cases"] == len(spectral) == 42 and len(set(seeds.values())) == 2,
          "spectral preflight coverage")
    return dict(runtime=hw, cases=len(spectral), spectral_max=max(float(r["relative"]) for r in spectral),
                learned_max=max(proof["relative"]), learned_pilot_steps=[143,285,428],
                graph_lowered_match=probe["info"]["lowered"] == run["li"]["lowered"],
                graph_compiled_match=probe["info"]["compiled"] == run["li"]["compiled"])


def inputs(case, run, starts, parent):
    report = load(starts/"starts.json")
    check(report["plan"] == parent and all(report[k] == run[k] for k in ("input","ids","source"))
          and report["groups_compared"] == dict(test=30, validate=40, reserve=30)
          and hash_text(report["previous_inputs"]), "starts contract")
    x = np.load(starts/"input.npy",allow_pickle=False)
    check(x.shape == (case.count,64,33) and x.dtype.str == "<c16" and np.isfinite(x).all()
          and not (x[:,0,0].any() or x[:,32,:].any() or x[...,32].any())
          and array_id(x) == run["input"] and [array_id(z) for z in x] == [r["input"] for r in run["ids"]]
          and [r["trajectory"] for r in run["ids"]] == case.ids
          and all(hash_text(r["raw"]) for r in run["ids"]) and hash_text(run["source"]),
          "trajectory and initial hashes")
    all_dups = report["duplicates"]
    local = [r for r in all_dups if r["other"] == case.name]
    check(local == tail.duplicate_records(run["ids"], {}) and all(r["field"] in ("input","raw")
          and r["other"] in (*report["groups_compared"],case.name)
          and 0 <= r["trajectory"] < case.count
          and 0 <= r["index"] < report["groups_compared"].get(r["other"],r["trajectory"])
          for r in all_dups), "duplicates")
    return dict(starts=digest(starts/"starts.json"), initial=digest(starts/"input.npy"),
                previous_inputs=report["previous_inputs"], duplicates=all_dups,
                within_cohort_rechecked=True, prior_groups_rechecked=False)


def sources(run):
    """Normalize MATCH-relative deployment paths to the TRANSPORT-relative independent schema."""
    checked = {}
    for rel, value in run["code"].items():
        path = (EXP/"match"/rel).resolve()
        check(path.is_relative_to(EXP) and not os.path.isabs(rel) and digest(path) == value,
              ("deployment source", rel))
        checked[str(path.relative_to(EXP))] = value
    check(all(checked.get(k) == v for k,v in (CONTRACT|counter.PINS).items())
          and set(ADDED) <= checked.keys(), "missing code or dependency changed")
    return {os.path.relpath(EXP/path, EXP/"transport"): h for path,h in checked.items()}


def registration(work, parent, run, code):
    # The LI ledger contains the original training and 124-candidate records,
    # not the old cross-cohort duplicate-history files required only by run_tail.
    evidence = bind(certify.evidence, HISTORY=())
    rebuild = bind(certify.registration, evidence=evidence)
    spec = dict(config=parent, code=code, prepare_s=run["prepare_s"], compile_s=run["spectral_compile_s"],
                hardware=dict(run["hardware"], precision="float64/complex128"))
    train = certify.training(work/"kf/dev-first")
    result = rebuild(spec, parent, train)
    return result


def inspect(work, folder, starts, locked, ancestor):
    check(hash_text(locked) and hash_text(ancestor) and digest(LOCK) == locked
          and digest(PARENT) == ancestor, "predeclared lock SHA-256")
    marker = seal(folder)
    cfg, parent, run = load(LOCK), load(PARENT), load(folder/"run.json")
    expected = configuration(CASE, parent, ancestor, CONTRACT["li50/REGISTER.md"])
    check(cfg == expected == run["config"] and run["seed"] == native.SEED
          and run["li_sha256"] == LI_SHA and run["weights"] == load(EXP/"learned/tensors.json")
          and close(run["step_duration"], CASE.interval) and close(CASE.interval,142.5*LI_DT),
          "undeclared group or learned model")
    code = sources(run)
    jobs = {j["tag"]:j for j in expected["jobs"]}
    development = registration(work, parent, run, code)
    info = dict(lock=locked, parent=ancestor, seal=digest(folder/"complete.json"),
                resumed=marker["resumed"], elapsed_s=marker["elapsed_s"], source=run["source"],
                code_count=len(code), input=run["input"], prepare_s=run["prepare_s"],
                compile_s=run["spectral_compile_s"], development=development,
                learned=learned(work,run["weights"]), **inputs(CASE,run,starts,ancestor),
                restarts=restarts(CASE,jobs,folder,marker),
                pilot=gates(CASE,jobs,locked,run,load(ROOT/"validation/checks.json"),
                            load(EXP/"match/validation/cpu32.json")))
    return run,cfg,jobs,info,code

