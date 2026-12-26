"""Independent CPU audit of the registered 50x12 LI deployment. Run after official scoring only."""
from argparse import ArgumentParser
import json
from pathlib import Path

from panel import (ROOT, HERE, EXP, CASE, TOOLS, check, rows, digest, np, tail, ledger,
                   graph_totals, starts_equivalent, LI, steps, close)
from contract50 import inspect
from continuity import recoveries
from observations import Evaluation, inspect_results, effective
from reserve_fields import Physical
from sweep_contract import DRAWS
from scipy.special import betaincinv


def decision(r):
    accurate = not r["candidate_failed"] and bool(r["common"]) and r["low975"] > 0.
    stable = not r["candidate_failed"] and r["base_failed"] > 0 and r["exact_two_sided"] < .025
    return dict(within=r["within"], accuracy=bool(accurate), stability=bool(stable),
                joint=bool(accurate and stable and r["within"]))


def cold(methods,rec,info):
    a,b = methods["ladder"], methods["li"]
    sa = sum(r["ladder"] for r in info["restarts"].values())
    sb = sum(r["li"] for r in info["restarts"].values())
    t = rec["with_fit_s"]+info["compile_s"]
    check(close(rec["job_s"],a["job_s"]) and close(rec["base_job_s"],b["job_s"]),
          "deployment price")
    return dict(seconds=t, ratio_vs_li_job=t/b["job_s"], with_fit_units=rec["with_fit_fft"],
                ratio_vs_li_fft=rec["with_fit_fft"]/b["fft_units"],
                ratio_plus_archived_restart_setups=(t+sa)/(b["job_s"]+sb),
                restart_setup_s=dict(li=sb,ladder=sa))


def recalculate(case,folder,cache,run,cfg,jobs,code,info,stream,meta,
                side=256,root=EXP,reps=DRAWS):
    tracks,clocks,failures,costs = ledger(case,folder,run,jobs)
    graphs = graph_totals(case,jobs,costs)
    checkpoints = recoveries(case,jobs,folder,cache,clocks)
    detail = dict(detail=[t for t in cfg["detail"] if t != "li"])
    deployment = tail.amortized(case,dict(code=code),detail,jobs,costs,root)
    check(len(deployment) == 121, "calibration deployment rows")
    ev = Evaluation(jobs)
    grid = Physical(case.n,case.cells)
    reference, inputs = ev.public(case,grid,run,folder,cache,stream,meta,side)
    roundtrips = starts_equivalent(jobs,clocks,inputs[0])
    data = {"public": reference}
    masks = {"public": np.zeros(case.count,bool)}
    diagnostics,entries = {},{}
    for tag,j in jobs.items():
        try:
            a,d = ev.recover(case,grid,j,cache,tracks[tag],clocks[tag],failures[tag],inputs)
            data[tag] = a
            y = effective(case,j,tracks[tag],a["first_over"])
            entries[tag] = y
            masks[tag] = np.array([int(r["failed_step"]) != 0 for r in y])
            check(np.array_equal(masks[tag], np.isnan(a["first"][:,0])), "inconsistent failure treatment")
            d["first_field_recomputed"] = True
            d["guard_requests"] = sum(int(r["requests"] or 0) for r in y)
            d["guard_executions"] = sum(int(r["rescales"]) for r in y)
            d["strictly_over_before_native"] = int(sum(bool(int(r["first_over"])) and
                                                   bool(r["native_step"]) for r in y))
            diagnostics[tag] = d
        except (OSError,KeyError,ValueError) as exc:
            raise ValueError(f"{tag}: {exc}") from exc
    methods,tables = ev.compare(case,jobs,cfg,data,masks,entries,costs,clocks,reps)
    tables.update(reference=ev.refs, amortized=deployment)
    main, = [r for r in tables["decision"] if r["base"] == "li"]
    check(main["registered"] and sum(r["registered"] for r in tables["decision"]) == 1,
          "non-registered contrast")
    conclusion = decision(main)
    check(conclusion["joint"] == main["meets_joint"], "incoherent joint decision")
    direct = decision(ev.info["signed_contrast"])
    sensitivity = conclusion != direct
    even = [r for r in tables["even_pairs"] if r["tag"] == "ladder" and r["base"] == "li"]
    amort, = [r for r in deployment if r["tag"] == "ladder" and r["base"] == "li"]
    times = {}
    for tag,job in jobs.items():
        t0 = clocks[tag][0]
        switch = int(job["early"] is not None)*6 if job["main"] else 0
        t1 = clocks[tag][1] if switch else None
        times[tag] = dict(first_block_steps=int(t0["steps_done"]), first_block_s=float(t0["wall_s"]),
                          change_at=switch or None, switch_s=float(t1["transfer_s"]) if t1 else 0.)
    failures95 = {}
    for t in ("ladder","li"):
        v, = [r for r in tables["means"] if r["tag"] == t]
        count = v["failures"]
        upper = float(betaincinv(count+1,case.count-count,.95)) if count < case.count else 1.
        failures95[t] = dict(failed=count, total=case.count, one_sided=upper, two_sided=v["rate_hi"])
    events = [dict(trajectory=int(r["trajectory"]), native_step=int(r["failed_step"]),
                   time=float(r["failed_time"]), nonfinite=not np.isfinite(float(r["max_speed_squared"])),
                   first_over=int(a["first_over"])) for r,a in zip(tracks["li"],entries["li"],strict=True)
              if int(r["failed_step"])]
    report = dict(group=case.name, primary="ladder", reference="li", members=case.count,
             blocks=len(case.chunks()), ledger_rows=len(case.chunks())*len(jobs), full=[case.burn,case.horizon],
             even=[int(case.even()[0]),int(case.even()[-1]),len(case.even())], bits=case.bits,
             li_output_frames=case.count*case.horizon, li_last_step=int(steps(LI,case.horizon)),
             native_and_effective=diagnostics, spectral_start_roundtrip=roundtrips,
             observations=ev.info, deployment=graphs, checkpoints=checkpoints, starts=times, methods=methods,
             li_native_events=events, needs_native_review=bool(events),
             full_vs_li=main, even_vs_li=even, failure_upper95=failures95,
             cold_primary=cold(methods,amort,info), formal=conclusion, signed_pass=direct,
             order_sensitive=sensitivity, draws=reps, rtol=5.e-11, atol=1.e-12,
             worst_imaginary=grid.reality, first_direct_vs_fourier=grid.cross.tolist(),
             direct_vs_fourier=grid.worst.tolist())
    return report,data,tables


def compare(folder,report,data,tables):
    reference = rows(folder/"reference.csv")
    check([int(q["trajectory"]) for q in reference] == list(range(report["members"]))
          and all(set(q) == {"trajectory","sha","max_field","max_shell","max_moment"}
          and all(0 <= float(q[k]) < np.inf for k in ("max_field","max_shell","max_moment"))
          for q in reference), "reference integrity checks")
    delta = report["native_and_effective"]["li"]["worst_roundoff"]
    report.update(inspect_results(folder,data,tables,delta))
    report["status"] = ("mismatch" if report["mismatches"] else
                        "sensitive" if report["order_sensitive"] else
                        "review_native" if report["needs_native_review"] else "ok")
    return report


def audit(work,spool,folder,cache,starts,pinned,parent):
    run,cfg,jobs,info,code = inspect(work,folder,starts,pinned,parent)
    stream,meta = tail.opened(work,spool)
    report,data,tables = recalculate(CASE,folder,cache/CASE.name,run,cfg,jobs,code,info,stream,meta)
    report["provenance"] = info
    report["independent_sha256"] = {**TOOLS, **{"li50/independent/"+k: digest(HERE/k) for k in (
        "audit50.py","contract50.py","panel.py","continuity.py","observations.py","tools.sha256",
        "contract.sha256","PLAN.md")}}
    return compare(folder,report,data,tables)


def main():
    cli = ArgumentParser(description=__doc__)
    for name,label in (("work","KF metadata and public LI model root"),("spool","compressed cache parent"),
                        ("starts","same initial data directory as paired50.py --folder"),
                        ("cache","LI run cache parent, next50 is appended")):
        cli.add_argument("--"+name,required=True,type=Path,help=label)
    cli.add_argument("--folder",type=Path,default=ROOT/"results"/CASE.name,
                     help="LI results directory itself, default li50/results/next50")
    cli.add_argument("--pinned",required=True,help="pre-run SHA-256 of li50/locked/next50.json")
    cli.add_argument("--parent",required=True,help="pre-run SHA-256 of cascade/locked/next50.json")
    cli.add_argument("--out",type=Path,help="summary JSON path, defaults to stdout")
    args = vars(cli.parse_args())
    path = args.pop("out")
    report = audit(**args)
    txt = json.dumps(report,allow_nan=False,default=lambda x:x.item(),indent=2,ensure_ascii=False)+"\n"
    if path is None:
        print(txt,end="")
    else:
        temp = path.with_suffix(".tmp")
        temp.write_text(txt)
        temp.replace(path)
        print(report["status"],"blocks",report["ledger_rows"],"mismatches",report["mismatches"],
              "joint",report["formal"]["joint"],"native_review",report["needs_native_review"])
    if report["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
