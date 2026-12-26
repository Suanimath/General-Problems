"""Independent CPU reaudit of companions. Requires a sealed, fully scored 50x9 panel."""
from argparse import ArgumentParser
import json
from pathlib import Path

from invoice import (HERE, ROOT, EXP, FIXED, CASE, NET, TAGS, li, tail, np, check, digest,
                     rows, ledger, graphs, array_id, audit50, close)
from signals import Evaluation, recoveries, effective, inspect_results
from provenance import inspect, sealed, TABLES
from reserve_fields import Physical
from sweep_contract import DRAWS
from scipy.special import betaincinv


def native_summary(tag,velocity,tracks,bill):
    healthy = [r for r in velocity if r["success"]]
    return dict(tag=tag,mac=bill["mac_batch"],extra_batches=bill["extra_batches"],
                measured_fft=bill["measured_fft"],successful=len(healthy),
                div_mean=np.mean([r["div_mean"] for r in healthy]) if healthy else None,
                div_peak=max((r["div_peak"] for r in healthy),default=None),
                checked_steps=sum(int(r["checked_steps"]) for r in tracks),
                nonfinite=sum(int(r["nonfinite"]) for r in tracks))


def cold(tag,methods,invoice,info):
    [item] = [r for r in invoice if r["tag"]=="ladder" and r["base"]==tag]
    a,b = methods["ladder"],methods[tag]
    check(close(a["job_s"],item["job_s"]) and close(b["job_s"],item["base_job_s"]),
          "amortized setup mismatch")
    setup = {t:sum(x[t] for x in info["restarts"].values()) for t in ("ladder",tag)}
    job = item["with_fit_s"]+info["compile_s"]
    return dict(seconds=job,ratio_vs_job=job/b["job_s"],with_fit_units=item["with_fit_fft"],
                ratio_vs_fft=item["with_fit_fft"]/b["fft_units"],restart_setup_s=setup,
                plus_archived_restart_ratio=(job+setup["ladder"])/(b["job_s"]+setup[tag]))


def decisions(tables,ev,invoice,methods,info,totals):
    full,even,formal,signed,charge,initial = {},{},{},{},{},{}
    for r in tables["decision"]:
        tag = r["base"]
        registered = tag in NET
        result = audit50.decision(r)
        r.update(registered=registered,meets_joint=bool(registered and result["joint"]))
        if not registered:
            continue
        formal[tag] = result
        signed[tag] = audit50.decision(ev.info["signed_contrast"][tag])
        full[tag] = r
        even[tag] = [q for q in tables["even_pairs"] if q["tag"]=="ladder" and q["base"]==tag]
        initial[tag] = cold(tag,methods,invoice,info)
        bill = totals[tag]["measured_fft"]
        ratio = methods["ladder"]["fft_units"]/bill
        charge[tag] = dict(fft_ratio_with_checks=ratio,full_ratio_with_checks=methods["ladder"]["full_charge"]/bill,
                           under_both_timers=r["under_wall_and_device"],
                           joint_with_checks=bool(result["accuracy"] and result["stability"]
                                                   and r["under_wall_and_device"] and ratio<=1))
    check(set(formal)==set(NET) and len(tables["decision"])==8 and all(even.values()),
          "missing registered comparison")
    return dict(formal=formal,signed_pass=signed,order_sensitive=formal!=signed,
                full_vs=full,even_vs=even,cold_primary=initial,budget_sensitivity=charge)


def recalculate(case,folder,cache,run,cfg,jobs,code,info,stream,meta,side=256,root=EXP,reps=DRAWS):
    check(tuple(jobs)==TAGS, "roster or chronological order")
    tracks,clocks,failures,costs = ledger(case,folder,run,jobs)
    deployment = graphs(case,jobs,costs,clocks)
    snapshots = recoveries(case,jobs,folder,cache,clocks)
    spectral = {k:j for k,j in jobs.items() if k not in NET}
    invoice = tail.amortized(case,dict(code=code),dict(detail=list(spectral)),jobs,costs,root)
    check(len(invoice)==56, "amortization coverage")
    ev = Evaluation(jobs)
    grid = Physical(case.n,case.cells)
    truth,inputs = ev.public(case,grid,run,folder,cache,stream,meta,side)
    converted = li.starts_equivalent(spectral,clocks,inputs[0])
    check(all(clocks[t][0]["first"]==array_id(inputs[0]) for t in NET), "network inputs")
    data,masks = {"public":truth},{"public":np.zeros(case.count,bool)}
    entries,diagnostics,events,upper,starts = {},{},{},{},{}
    velocity,native = [],[]
    for tag,j in jobs.items():
        try:
            a,d = ev.recover(case,grid,j,cache,tracks[tag],clocks[tag],failures[tag],inputs)
            data[tag] = a
            outcome = effective(case,j,tracks[tag],a["first_over"])
            entries[tag] = outcome
            bad = np.array([int(r["failed_step"])!=0 for r in outcome])
            masks[tag] = bad
            check(np.array_equal(bad,np.isnan(a["first"][:,0])), "failure inclusion")
            count = int(bad.sum())
            upper[tag] = dict(failed=count,total=case.count,
                one_sided=float(betaincinv(count+1,case.count-count,.95)) if count<case.count else 1.)
            d.update(first_field_recomputed=True,guard_requests=sum(int(r["requests"] or 0) for r in outcome),
                     guard_executions=sum(int(r["rescales"]) for r in outcome),
                     over_before_native=sum(bool(r["first_over"] and r["native_step"]) for r in outcome))
            head = clocks[tag][0]
            starts[tag] = dict(steps=int(head["steps_done"]),first_wall_s=float(head["wall_s"]),
                first_device_s=float(head["device_s"]),transfer_wall_s=costs[tag]["transfer_s"],
                transfer_device_s=costs[tag]["transfer_device_s"])
            diagnostics[tag] = d
            events[tag] = [dict(trajectory=i,first_over=int(r["first_over"]),
                native_step=int(r["native_step"]),effective=int(r["failed_step"]),
                effective_time=float(r["failed_time"]),nonfinite=int(r["nonfinite"] or 0) if tag in NET else None,
                checked_steps=int(r["checked_steps"] or 0) if tag in NET else None)
                for i,r in enumerate(outcome) if bad[i]]
            if tag in NET:
                check(np.array_equal(~bad,[r["success"] for r in ev.velocity]), "velocity survivors")
                velocity.extend(ev.velocity)
                native.append(native_summary(tag,ev.velocity,tracks[tag],deployment["totals"][tag]))
        except (OSError,KeyError,ValueError) as exc:
            raise ValueError(f"{tag}: {exc}") from exc
    methods,tables = ev.compare(case,jobs,cfg,data,masks,entries,costs,clocks,reps)
    tables.update(reference=ev.refs,amortized=invoice,velocity=velocity,native=native)
    check(set(tables)==TABLES, "incomplete ledgers")
    conclusions = decisions(tables,ev,invoice,methods,info,deployment["totals"])
    report = dict(group=case.name,primary="ladder",references=list(NET),members=case.count,
        blocks=len(case.chunks()),ledger_rows=len(case.chunks())*len(jobs),full=[case.burn,case.horizon],
        even=[int(case.even()[0]),int(case.even()[-1]),len(case.even())],bits=case.bits,
        native_and_effective=diagnostics,spectral_start_roundtrip=converted,observations=ev.info,
        deployment=deployment,checkpoints=snapshots,methods=methods,starts=starts,failure_events=events,
        native=native,needs_native_review=any(e["native_step"] for t in NET for e in events[t]),
        failure_upper95=upper,draws=reps,rtol=li.RTOL,atol=li.ATOL,**conclusions,
        worst_imaginary=grid.reality,first_direct_vs_fourier=grid.cross.tolist(),
        direct_vs_fourier=grid.worst.tolist())
    return report,data,tables


def compare(folder,report,data,tables):
    reference = rows(folder/"reference.csv")
    check([int(q["trajectory"]) for q in reference]==list(range(report["members"]))
          and all(set(q)=={"trajectory","sha","max_field","max_shell","max_moment"}
          and all(0<=float(q[k])<np.inf for k in ("max_field","max_shell","max_moment"))
          for q in reference), "reference diagnostics")
    report.update(inspect_results(folder,data,tables,None))
    report["status"] = ("mismatch" if report["mismatches"] else
                        "sensitive" if report["order_sensitive"] else "ok")
    return report


def audit(work,spool,folder,cache,starts,pinned,parent,cascade):
    run,cfg,jobs,info,code = inspect(work,folder,starts,pinned,parent,cascade)
    stream,meta = tail.opened(work,spool)
    report,data,tables = recalculate(CASE,folder,cache/CASE.name,run,cfg,jobs,code,info,stream,meta)
    report["provenance"] = info
    report["independent_sha256"] = {**li.TOOLS,**FIXED,**{
        "companions/reaudit/"+name:digest(HERE/name)
        for name in ("audit.py","invoice.py","provenance.py","signals.py","reviewed.sha256","PLAN.md")}}
    compare(folder,report,data,tables)
    sealed(folder)
    check(digest(folder/"complete.json")==info["seal"], "deployment changed during audit")
    return report


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("work","spool","starts","cache"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--folder",type=Path,default=ROOT/"results"/CASE.name)
    for name,which in (("pinned","companions"),("parent","li50"),("cascade","cascade")):
        cli.add_argument("--"+name,required=True,help=which+"/locked/next50.json predeclared SHA-256")
    cli.add_argument("--out",type=Path)
    args = vars(cli.parse_args())
    path = args.pop("out")
    result = audit(**args)
    text = json.dumps(result,allow_nan=False,default=lambda x:x.item(),indent=2,ensure_ascii=False)+"\n"
    if path is None:
        print(text,end="")
    else:
        temp = path.with_suffix(".tmp")
        temp.write_text(text)
        temp.replace(path)
        print(result["status"],"rows",result["ledger_rows"],"mismatches",result["mismatches"],
              "formal",result["formal"],"review native failures",result["needs_native_review"])
    if result["status"]!="ok":
        raise SystemExit(1)


if __name__=="__main__":
    main()
