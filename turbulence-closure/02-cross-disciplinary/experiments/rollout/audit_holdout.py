"""Validate raw records and rebuild paired metrics without opening a DNS data file."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import statistics as st

HERE = Path(__file__).resolve().parent
OUT = HERE/"holdout"
REPORT = OUT/"tables"
METHODS = ("ngm4", "ngm6", "visible", "band")
COUNTS = {"ngm4":18, "ngm6":25, "visible":10,
          "band":5+14*(200/192)**2*math.log(200)/math.log(192)}
WORK = {"ngm4": 690, "ngm6": 500, "visible": 1250, "band": 615}
METRICS = ("mean_E", "mean_Z", "end_E", "end_Z", "velocity", "vorticity", "cc")
GPU_CERT_ID = "9456c1d60b465f719585a3b808a127b751d4170151a9e5afe3011f13707cabdc"
DATA_ID = "fc4a690c1b92ab1cd8fb7d3caa48a3949ebdb3f39fd44f43670326c88f442ffe"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def close(a, b, label, tol=1e-12):
    require(math.isclose(a, b, rel_tol=1e-10, abs_tol=tol), f"{label} {a} != {b}")


def save(name, values):
    dest = REPORT/(name+".csv")
    if not values:
        return
    with dest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=values[0], lineterminator="\n")
        w.writeheader()
        w.writerows(values)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vector(row, key):
    return [row["shell"][f"{key}{k}"] for k in range(1, 65)]


def relative(x, y):
    return math.sqrt(math.fsum((a-b)**2 for a, b in zip(x, y, strict=True))
                     /math.fsum(b*b for b in y))


def average_spectrum(trace, key):
    require(len(trace) == 6, "incomplete trajectory")
    series = [vector(r, key) for r in trace]
    return [math.fsum([a/2, b, c, d, e, f/2])/5 for a, b, c, d, e, f in zip(*series)]


def observations(trace, dns):
    result = {}
    for k in ("E", "Z"):
        end = relative(vector(trace[-1], k), vector(dns[-1], k))
        avg = relative(average_spectrum(trace, k), average_spectrum(dns, k))
        result["mean_"+k], result["end_"+k] = avg, end
    result.update({m: trace[-1]["error"][m] for m in ("velocity", "vorticity", "cc")})
    return result


def verify_trace(record, dns, reference=False):
    trace = record["trace"]
    complete = record["status"] == "complete"
    if complete:
        require(len(trace) == 6, "six common times needed")
        require(trace[-1]["step"] == record["attempted"], "unrecorded final state")
    require(trace[0]["field_id"] == dns[0]["field_id"], "different start")
    out = {}
    for i, row in enumerate(trace):
        close(row["t"], .05*i, "output time")
        close(row["step"]*record["dt"], .05*i, "step*time")
        for key, name in (("E", "energy"), ("Z", "enstrophy")):
            total = math.fsum(v for k, v in row["shell"].items() if k.startswith(key))
            close(total, row["filtered"][name], "sum over shells")
            if i:
                b = row["budget"]
                rate = b[key+"_nl_step"]+b[key+"_injection"]-b[key+"_drag"]-b[key+"_visc"]
                residual = b[key+"_dt"]-rate
                close(residual, b[key+"_defect"], "discrete budget", tol=5e-11)
                for quantity in ("defect", "resolved"):
                    col = key+"_"+quantity
                    out[col] = max(out.get(col, 0.), abs(b[col]))
        if reference or i >= len(dns):
            continue
        err, ref = row["error"], dns[i]
        for k, kind, field in (("E", "energy", "velocity"), ("Z", "enstrophy", "vorticity")):
            close(relative(vector(row, k), vector(ref, k)), err["relative_spectrum_"+k],
                  "per-time spectral error", 3e-15)
            a, c = row["filtered"][kind], ref["filtered"][kind]
            val = (a+c-err["dot_"+field])/c
            close(val, err[field]**2, "field error from inner product", tol=2e-13)
            if k == "Z":
                close(err["dot_vorticity"]/(2*math.sqrt(a*c)), err["cc"], "correlation")
        if "correction" in row:
            info = row["correction"]
            require(0 <= info["mu"] <= .75 and info["nu"] >= 0, "invalid band parameters")
            close(info["slack"], info["output_Z"]-4*64**2*info["output_E"], "moment slack")
    if record.get("method") == "band" and complete:
        require(record["checked"] == record["steps"], "correction checks missing")
    return out


def audit_frame(frame, check_sources=True):
    folder = OUT/f"frame_{frame:02d}"
    done = json.loads((folder/"complete.json").read_text())
    expected = {"input.json", "dns.json"} | {
        f"{name}_{budget}.json" for name in METHODS for budget in ("main", "work")
        if (name, budget) != ("ngm6", "work")}
    require(set(done["files"]) == expected, "incomplete checksum list")
    require(done["ngm6_work_reuses"] == "ngm6_main", "NGM6 reuse not identified")
    for name, sha in done["files"].items():
        require(digest(folder/name) == sha, f"{folder/name} digest mismatch")
    load = lambda name: json.loads((folder/(name+".json")).read_text())
    inp, dns = load("input"), load("dns")
    require(inp["setup"]["file_sha256"] == DATA_ID, "source data identifier changed")
    require(inp["info"]["frame"] == frame and inp["info"]["field_shape"] == [1024, 1024],
            "wrong input frame")
    text = json.dumps([inp["setup"], inp["info"]], sort_keys=True, separators=(",", ":"))+"\n"
    recorded = hashlib.sha256(text.encode()).hexdigest()
    require(recorded == inp["id"] == done["id"] == dns["id"], "trajectory identity mismatch")
    setup = inp["setup"]
    require(setup["work"] == WORK and setup["main_steps"] == 500 and
            setup["protocol"] == "faac7e4" and setup["dns_steps"] == 2000 and
            setup["horizon"] == .25 and setup["zenodo"] == 17173020, "different protocol")
    require(inp["info"]["axes"] == "yx", "inconsistent axes")
    backend = "gpu" if setup.get("backend")=="cuda-graph" else "cpu"
    if backend == "gpu":
        require(done["backend"] == dns["backend"] == "cuda-graph","missing GPU engine identifier")
        require(done["validation_sha256"]==setup["validation_sha256"]==GPU_CERT_ID and
                setup["sources"]["../gpu/validation.json"]==GPU_CERT_ID, "wrong GPU validation")
        cert = json.loads((HERE.parent/"gpu"/"validation.json").read_text())
        require(cert["short"]["status"]=="passed" and len(cert["short"]["runs"])==8,
                "incomplete GPU validation")
        require(setup["validation_cpu_sha256"]==cert["cpu_archive_sha256"],
                "different validation origin")
        for key in ("device","torch","cuda","graph","precision"):
            require(setup[key]==cert["environment"][key], "GPU runtime mismatch")
        require(dns["executed"]==dns["attempted"]==2000, "incomplete GPU reference")
    src_names = {"HOLDOUT_PLAN.md","solver.py","ring.py","native.py","native_dns.c",
                 "fastfft.py","run.py","budget_run.py","holdout.py"}
    if backend=="gpu":
        src_names.update({"gpu_holdout.py","../gpu/cuda_solver.py","../gpu/reproduce.py",
                          "../gpu/verify.py","../gpu/validation.json"})
        for filename, signature in cert["environment"]["source_sha256"].items():
            key = filename if filename in src_names else "../gpu/"+filename
            require(setup["sources"][key] == signature, "solver changed since GPU validation")
    require(set(setup["sources"]) == src_names, "missing or unknown solver sources")
    if check_sources:
        for name, sha in inp["setup"]["sources"].items():
            require(digest(HERE/name) == sha, f"frozen program changed: {name}")
    require(dns["field_stack_id"] == done["reference_id"], "different DNS reference")
    require(dns["trace"][0]["field_id"] == inp["w0_id"], "initial filter mismatch")
    require(dns["n"] == 1024 and dns["dt"] == .000125, "reference resolution")
    d = verify_trace(dns, dns["trace"], True)
    start = dns["trace"][0]
    dns_row = dict(frame=frame, backend=backend, status=dns["status"], id=inp["id"],
                   source_id=inp["info"]["raw_sha256"], ref_id=dns["field_stack_id"],
                   dns_cpu=dns.get("cpu_s",""), dns_gpu=dns.get("gpu_s",""),
                   dns_wall=dns["wall_s"], dns_setup=dns.get("setup_s",""),
                   cuda_peak=done.get("peak_cuda_allocated_bytes",""),
                   cuda_reserved=done.get("peak_cuda_reserved_bytes",""),
                   dns_total_wall=dns["total_wall_s"], attempts=dns["attempted"],
                   resumes=dns["restarts"], peak_rss_kib=done["peak_rss_kib"],
                   retention_E=start["filtered"]["energy"]/start["native"]["energy"],
                   retention_Z=start["filtered"]["enstrophy"]/start["native"]["enstrophy"],
                   raw_omega_rms=inp["info"]["raw_omega_rms"],
                   forced_re=inp["info"]["forced_re"], transverse_re=inp["info"]["transverse_re"],
                   E0=start["filtered"]["energy"], Z0=start["filtered"]["enstrophy"],
                   max_filtered_cfl=max(x["filtered"]["cfl"] for x in dns["trace"]), **d)
    data, samples = [], []
    for regime in ("main", "work"):
        for name in METHODS:
            reused = regime == "work" and name == "ngm6"
            label = name+("_main" if reused else "_"+regime)
            rec = load(label)
            require(rec["ref_id"] == done["reference_id"] and rec["id"] == recorded, "wrong pairing")
            require(rec["method"] == name and rec["steps"] == (WORK[name] if regime == "work" else 500),
                    "different LES setup")
            close(rec["steps"]*rec["dt"], .25, "LES duration")
            require(rec["budget"] == ("main" if reused else regime), "wrong recorded budget")
            close(rec["nominal_fft192"], rec["steps"]*COUNTS[name], "nominal work")
            if regime == "work":
                require(12400 <= rec["nominal_fft192"] <= 12500, "out of transform budget")
            diagnostics = verify_trace(rec, dns["trace"])
            require((backend+"_s") in rec and rec[backend+"_s"]>=0, "invalid solver timing")
            if backend == "gpu" and rec["status"] == "complete":
                require(rec["executed"]==rec["attempted"]==rec["steps"] and
                        rec["backend"]=="cuda-graph", "wrong GPU trajectory")
            common = dict(frame=frame, backend=backend, regime=regime, method=name)
            for row in rec["trace"][1:]:
                if "error" in row:
                    samples.append(dict(**common, t=row["t"], **row["error"]))
            ok = rec["status"] == dns["status"] == "complete"
            metrics = {k: "" for k in METRICS}
            if ok:
                metrics.update(observations(rec["trace"], dns["trace"]))
                for k in ("mean_E", "mean_Z"):
                    close(metrics[k], rec[k], "trapezoidal spectrum", 3e-15)
            data.append(dict(**common, status=rec["status"], reference=dns["status"], ok=int(ok),
                             **metrics, steps=rec["steps"], dt=rec["dt"], nominal=rec["nominal_fft192"],
                             cpu=rec.get("cpu_s",""), gpu=rec.get("gpu_s",""),
                             setup_s=rec.get("setup_s",""),wall=rec["wall_s"], total_wall=rec["total_wall_s"],
                             attempted=rec["attempted"], reused_ngm6=int(reused),
                             max_filtered_cfl=max(x["filtered"]["cfl"] for x in rec["trace"]),
                             triggers=rec.get("triggers", ""), capped=rec.get("capped", ""),
                             max_excess=rec.get("excess", ""),
                             **{key: diagnostics.get(key, "") for key in
                                ("E_resolved", "Z_resolved", "E_defect", "Z_defect")}))
    return dns_row, data, samples


def verify_cached_fields(d):
    """Optional stronger check from local scratch arrays. Never uses source data."""
    import numpy as np
    from scipy.fft import irfft2
    path = HERE/"tmp"/"holdout"/(d["id"]+".npy")
    fields = np.load(path, allow_pickle=False, mmap_mode="r")
    require(hashlib.sha256(fields).hexdigest() == d["ref_id"], "DNS cache hash")
    trace = json.loads((OUT/f"frame_{d['frame']:02d}"/"dns.json").read_text())["trace"]
    n = 128
    require(fields.shape == (len(trace), n, n//2+1), "DNS filtered shape")
    # Re-expand the real FFT into a full complex spectrum and count each mode once.
    k = np.fft.fftfreq(n, 1/n)
    q = k[:, None]**2+k[None, :]**2
    index = np.floor(np.sqrt(q)+.5).astype(int)
    for w, row in zip(fields, trace, strict=True):
        require(hashlib.sha256(w).hexdigest() == row["field_id"], "cached field hash")
        require(np.all(w[n//2] == 0) and np.all(w[:,n//2] == 0) and w[0, 0] == 0,
                "DNS filtered Nyquist/mean")
        x = irfft2(w, norm="forward", workers=1)
        z = abs(np.fft.fft2(x, norm="forward"))**2*.5
        e = z/np.maximum(q, 1.)
        for name, field in (("E", e), ("Z", z)):
            new = np.bincount(index.ravel(), weights=field.ravel())[1:65]
            require(relative(new, vector(row, name)) < 1e-13, "DNS cache spectra")
        close(np.max(abs(x)), row["filtered"]["max_abs"], "peak omega")


def descriptive(rows, key):
    values = [r[key] for r in rows]
    if not values:
        return {}
    worst = min if key == "cc" else max
    return dict(mean=st.fmean(values), median=st.median(values), minimum=min(values),
                maximum=max(values), worst_frame=rows[values.index(worst(values))]["frame"])


def match(rows, common, budget):
    return {m: sorted([r for r in rows if r["regime"] == budget and r["frame"] in common and
                       r["method"] == m], key=lambda r:r["frame"]) for m in METHODS}


def summarize(ref, rows):
    summaries, pairs, differences, costs, common_frames = [], [], [], [], {}
    for regime in ("main", "work"):
        aligned = match(rows, {d["frame"] for d in ref}, regime)
        common = set.intersection(*({x["frame"] for x in aligned[m] if x["ok"]} for m in METHODS))
        common_frames[regime] = sorted(common)
        good = match(rows, common, regime)
        for m in METHODS:
            observed = aligned[m]
            require(len(observed) == len(ref), "methods not aligned")
            for backend in ("cpu","gpu"):
                group = [r for r in observed if r.get("backend","cpu")==backend]
                if not group:
                    continue
                failures = sum(x["status"] != "complete" for x in group)
                missing = sum(x["reference"] != "complete" for x in group)
                steps = sum(x["attempted"] for x in group)
                seconds = [x[backend] for x in group]
                costs.append(dict(regime=regime, method=m, backend=backend,
                                  clock="process_time" if backend=="cpu" else "cuda_event",
                                  source_frames=len(group),failed=failures, unavailable_reference=missing,
                                  common=sum(x["frame"] in common for x in group),
                                  nominal_per_case=group[0]["nominal"],steps_per_case=group[0]["steps"],
                                  attempted=steps,seconds=math.fsum(seconds),mean_s=st.fmean(seconds),
                                  median_s=st.median(seconds),ms_step=1e3*math.fsum(seconds)/steps,
                                  wall=math.fsum(x["wall"] for x in group),
                                  total_wall=math.fsum(x["total_wall"] for x in group),
                                  reused_ngm6=group[0]["reused_ngm6"],
                                  peak_cfl=max(x["max_filtered_cfl"] for x in group)))
            if not common:
                continue
            for key in METRICS:
                summaries.append(dict(regime=regime, method=m, metric=key, n=len(common),
                                      **descriptive(good[m], key)))
            if m == "band":
                continue
            for u, v in zip(good["band"], good[m], strict=True):
                require(u["frame"] == v["frame"], "misaligned paired errors")
                differences.append(dict(regime=regime, baseline=m, frame=u["frame"],backend=u.get("backend","cpu"),
                                        **{k: u[k]-v[k] for k in METRICS}))
            for key in METRICS:
                dx = [r[key] for r in differences if (r["regime"], r["baseline"]) == (regime,m)]
                sign = -1 if key == "cc" else 1
                maximum_loss = max(sign*x for x in dx)
                scores = [sign*x for x in dx]
                baseline = st.fmean(r[key] for r in good[m])
                reduced = [st.fmean(dx[:j]+dx[j+1:]) for j in range(len(dx))] if len(dx)>1 else []
                pairs.append(dict(regime=regime, baseline=m, metric=key, common=len(dx),
                                  mean_diff=st.fmean(dx), median_diff=st.median(dx),
                                  percent_decrease=(-100*st.fmean(dx)/baseline
                                                    if key!="cc" and baseline else ""),
                                  wins=sum(s < 0 for s in scores), ties=scores.count(0),
                                  losses=sum(s > 0 for s in scores),
                                  worst_diff=sign*maximum_loss,
                                  worst_frame=good[m][scores.index(maximum_loss)]["frame"],
                                  leave_one_out_min=min(reduced, default=""),
                                  leave_one_out_max=max(reduced, default="")))
    return summaries, pairs, differences, costs, common_frames


def runtime(ref, rows, common):
    unique = [r for r in rows if not r["reused_ngm6"]]
    d = dict(protocol="faac7e4", file_sha256=DATA_ID, n_references=len(ref),
             verified_frames=[d["frame"] for d in ref], common_frames=common,
             n_distinct_predictions=len(unique), n_paired_entries=len(rows),
             trajectories_restarted=sum(x["resumes"]>0 for x in ref),
             n_restarts=sum(x["resumes"] for x in ref),
             failed_references=[x["frame"] for x in ref if x["status"] != "complete"],
             failed_predictions=[(x["frame"], x["regime"], x["method"]) for x in unique
                                 if x["status"] != "complete"],
             attempted_dns=sum(x["attempts"] for x in ref),
             attempted_les=sum(x["attempted"] for x in unique),
             by_device={}, band={}, sampled_budget={})
    for backend in ("cpu","gpu"):
        refs = [x for x in ref if x["backend"]==backend]
        les = [x for x in unique if x["backend"]==backend]
        if not refs:
            continue
        lane_count = 2 if backend=="cpu" else 1
        d["by_device"][backend] = dict(
            frames=[x["frame"] for x in refs], clock="process_time" if backend=="cpu" else "cuda_event",
            attempted_dns=sum(x["attempts"] for x in refs),
            attempted_les=sum(x["attempted"] for x in les),
            dns_seconds=math.fsum(x["dns_"+backend] for x in refs),
            les_seconds=math.fsum(x[backend] for x in les),
            dns_wall=math.fsum(x["dns_wall"] for x in refs),
            les_wall=math.fsum(x["wall"] for x in les),
            peak_rss_kib_per_lane=[max((x["peak_rss_kib"] for x in refs if x["frame"]%lane_count==lane),
                                       default=None) for lane in range(lane_count)],
            accumulated_wall_per_lane=[
                math.fsum([x["dns_total_wall"] for x in refs if x["frame"]%lane_count==lane]+
                          [x["total_wall"] for x in les if x["frame"]%lane_count==lane])
                for lane in range(lane_count)])
        if backend=="gpu":
            d["by_device"][backend].update(
                cuda_peak_bytes=max(x["cuda_peak"] for x in refs),
                cuda_reserved_bytes=max(x["cuda_reserved"] for x in refs),
                validation_sha256=GPU_CERT_ID)
    for scope, cases in (("dns", ref), ("les", unique)):
        d["sampled_budget"][scope] = {
            key:max((x[key] for x in cases if x.get(key,"") != ""), default=None)
            for key in ("E_defect", "Z_defect", "E_resolved", "Z_resolved")}
    for regime in ("main", "work"):
        cases = [r for r in unique if r["method"] == "band" and r["regime"] == regime]
        d["band"][regime] = dict(attempted=sum(x["attempted"] for x in cases),
                                 triggers=sum(x["triggers"] for x in cases),
                                 capped=sum(x["capped"] for x in cases),
                                 max_excess=max(x["max_excess"] for x in cases))
    return d


def collect(partial=False, verify_cache=False):
    available = [j for j in range(20) if (OUT/f"frame_{j:02d}"/"complete.json").exists()]
    if not partial:
        require(len(available) == 20, f"expected all 20 frames, found {available}")
    ref, rows, samples = [], [], []
    config = {}
    for j in available:
        d, metadata, series = audit_frame(j)
        this_config = json.loads((OUT/f"frame_{j:02d}"/"input.json").read_text())["setup"]
        require(config.setdefault(d["backend"],this_config)==this_config,
                "different source, software or protocol on the same device")
        if verify_cache:
            verify_cached_fields(d)
        ref.append(d)
        rows.extend(metadata)
        samples.extend(series)
    if "cpu" in config and "gpu" in config:
        for item, sig in config["cpu"]["sources"].items():
            require(config["gpu"]["sources"][item]==sig,"model source differs across engines")
    if not partial and (OUT/"transfer.json").exists():
        transfer = json.loads((OUT/"transfer.json").read_text())
        require(transfer["certificate"]==GPU_CERT_ID, "wrong validation origin")
        require(digest(OUT/"progress.txt")==transfer["progress_sha256"],"progress log mismatch")
        require(transfer["cpu_frames"] == list(range(12)) and
                transfer["gpu_frames"] == [19,*range(12,19)],"incorrect handoff order")
        for engine in ("cpu","gpu"):
            require(config[engine]==transfer[engine+"_source"], "different engine source")
        for item in ref:
            frame = item["frame"]
            require(frame in transfer[item["backend"]+"_frames"],"incorrect engine for frame")
            require(digest(OUT/f"frame_{frame:02d}"/"complete.json")==
                    transfer["manifest_digests"][str(frame)],"frame marker changed")
        require(transfer["manifest_digests"]["0"]==config["gpu"]["validation_cpu_sha256"],
                "GPU validation used different CPU source")
    for k in ("source_id", "id", "ref_id"):
        require(len({d[k] for d in ref}) == len(ref), "duplicate frame, trajectory, or reference")
    return ref, rows, samples


def main(partial, verify_cache):
    ref, rows, samples = collect(partial, verify_cache)
    print(f"Verified {len(ref)} raw frame folders and {len(rows)} paired entries")
    if not ref:
        return
    summary, pair, dx, costs, common = summarize(ref, rows)
    totals = runtime(ref, rows, common)
    for k in ("failed_references", "failed_predictions", "attempted_dns", "attempted_les"):
        print(k, totals[k])
    if partial:
        return  # Never publish a partial table or subset scorecard.
    REPORT.mkdir(parents=True, exist_ok=True)
    for key, records in (("reference",ref), ("frames",rows), ("errors_over_time",samples),
                         ("summary",summary), ("paired",dx), ("pair_summary",pair), ("costs",costs)):
        save(key, records)
    (REPORT/"runtime.json").write_text(json.dumps(totals, indent=2, allow_nan=False)+"\n")
    for s in summary:
        if s["metric"] == "mean_E":
            print(s)
    for p in pair:
        if p["metric"] == "mean_E":
            print(p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true", help="audit completed frames only, no report")
    parser.add_argument("--verify-cache", action="store_true", help="also check local DNS .npy snapshots")
    args = parser.parse_args()
    main(args.partial, args.verify_cache)
