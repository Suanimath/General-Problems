"""Offline independent replay of the sealed 40 x 50 feedback archive. Never launches CUDA."""

from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace

from protocol40 import (c, tail, check, load, digest, rows, old, base, CASE, np, PRIMARY,
                        HERE, ROOT, LOCK, PARENT, TOOLS, CODE, FOCUS, hash_text,
                        verify_registration)
from capacity import inspect_profiles
from restart40 import check_initial, recovery, restart_times


# The inherited reserve verifier required that ngm6 and jh be listed FIRST.
# This panel still carries both frozen controls, but its comparisons are exploratory.
inspect_seal = c.specialize(old.reserve.inspect_seal, {
    'cfg["comparators"][:2] == list(CONTROLS)':
    'cfg["comparators"] == [t for t in jobs if t!=cfg["primary"]] and set(CONTROLS)<=jobs.keys()'})
archive = old.bind(c.archive, inspect_seal=inspect_seal)


def exploratory(table):
    check(all(not row["registered"] and not row["meets_joint"] for row in table.values()),
          "unexpected formal claim")
    return False


prior = SimpleNamespace(recompute=old.bind(c.remapped.recompute,registration=exploratory),
                       registration=exploratory, contrasts=base.prior.contrasts)
reliability = old.bind(tail.reliability,PRIMARY=PRIMARY)
sensitivity = old.bind(tail.sensitivity,PRIMARY=PRIMARY,base=SimpleNamespace(prior=prior),
                       reliability=reliability)


class BothOrders(c.Orders):
    def compute(self,args,stream,seal,side):
        focus = tuple(s for s in FOCUS if s in args[5])
        core = old.bind(base.Orders.compute,prior=prior,reserve=SimpleNamespace(CONTROLS=focus))
        report,tables,data = core(self,args,stream,seal,side)
        check(report["primary"]==PRIMARY and not report["both_registered_pass"]
              and len(report["primary_vs"])==len(args[5])-1,"unexpected decisions")
        # Also monitor sign and interval sensitivity without manufacturing formal claims.
        diag = report["reduction_order"]
        changed = []
        for name,ref in diag["full_controls"].items():
            for key in ("gained","low95","high95","low975","high975"):
                x,y = ref[key],report["primary_vs"][name][key]
                if x is not None and np.sign(x)!=np.sign(y):
                    changed.append(dict(base=name, statistic=key, physical=x,half=y))
        diag.update(exploratory_sign_changes=changed)
        return report,tables,data


def receipt(work,folder,cache,pinned,parent,starts,reserve):
    def validate(case,spec,cfg,jobs,lock,folder,starts):
        info,first = verify_registration(work,spec,cfg,jobs,pinned,parent)
        info["storage"] = inspect_profiles(jobs)
        info.update(tail.starts_check(folder,starts,reserve,spec,parent,first))
        return info

    run = old.bind(base.receipt,archive=archive,verify_plans=c.verify_plans,
                   input_lock=validate,amortized=tail.amortized)
    args,info,deployment = run(CASE,folder,LOCK,cache,pinned,starts)
    jobs,timed = args[5],args[9]
    check(len(jobs)==40 and len(deployment)==16*39 and len(CASE.chunks())==101,
          "not the 40 x 50 panel")
    check_initial(np.load(starts/"input.npy",allow_pickle=False),jobs,timed)
    info["checkpoints"] = recovery(CASE,folder,cache,args[3],jobs,timed)
    check(info["restart_setup_s"]==restart_times(CASE,folder,jobs),"setup receipts")
    return args,info,deployment


def finish(args,info,deployment,stream,meta,side=256):
    case,_,_,_,cfg,jobs,costs,failed,tracks,times = args
    repeats = tail.repeats(jobs,times,tracks,costs)
    limits = tail.li_limits(case,jobs,costs)
    compute = BothOrders(jobs)
    run = old.bind(base.finish,Orders=lambda _:compute,totals=c.totals)
    report = run(args,info,deployment,stream,meta,side)
    errors = {t:compute.native[t]["log_E"] for t in jobs}
    report.update(identical_runs=repeats,li_by_horizon=limits,
                  reliability=reliability(errors,failed,costs),
                  deduplicated=sensitivity(case,info["duplicates"],compute.native,failed,costs),
                  formal_claims=0,
                  focus={tag:report["primary_vs"][tag] for tag in FOCUS if tag in jobs})
    if "jhs22" in jobs and "eki" in jobs:
        report["jhs22_vs_eki"] = prior.contrasts(case,"jhs22",
            {tag:compute.native[tag] for tag in ("jhs22","eki")},failed,costs,
            np.ones(case.count,bool))["eki"]
    for name in ("protocol40.py","capacity.py","restart40.py","audit40.py","selftest40.py",
                 "PLAN.md","sources.sha256","tools.sha256","audit.sha256"):
        report["independent_sha256"]["feedback/independent/"+name] = digest(HERE/name)
    report["independent_sha256"].update(c.TOOLS | TOOLS)
    report["feedback_code"] = CODE
    check(cfg["primary"]==PRIMARY,"wrong focus")
    return report


def audit(work,spool,folder,starts,cache,pinned,parent,reserve=None):
    check(hash_text(pinned) and hash_text(parent) and digest(LOCK)==pinned
          and digest(PARENT)==parent and pinned!=parent,"both separately pinned plans required")
    # Do not open raw archives or samples before both prediction and scoring are complete.
    names = ("complete.json","run.json","setup.csv","times.csv","tracks.csv","scores.csv",
             "decision.csv","verified.json","reference.csv","cost.csv","pairs.csv","frontier.csv",
             "survival.csv","amortized.csv","starts.json","statistics.npz","statistics.sha256")
    check(all((folder/name).is_file() for name in names) and
          digest(folder/"statistics.npz")== (folder/"statistics.sha256").read_text().split()[0],
          "sealed forecasts and completed scoring required")
    for line in (HERE/"audit.sha256").read_text().splitlines():
        sha,key = line.split()
        check(digest(HERE/key)==sha,("changed auditor",key))
    c.pin_static()
    args,info,deployment = receipt(work,folder,cache/CASE.name,pinned,parent,starts,reserve)
    stream,meta = tail.opened(work,spool)
    return finish(args,info,deployment,stream,meta)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("work","spool","cache","starts","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--parent",required=True,help="previously pinned cascade/locked/next50.json SHA-256")
    parser.add_argument("--pinned",required=True,help="previously pinned feedback/locked/next50.json SHA-256")
    parser.add_argument("--reserve",type=Path,help="earlier 30-member directory or starts.json")
    parser.add_argument("--folder",type=Path,default=ROOT/"results/next50")
    options = vars(parser.parse_args())
    out = options.pop("out")
    check(out.suffix==".json" and out.resolve().parent==HERE,"write report in independent/ only")
    report = audit(**options)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,allow_nan=False,indent=2,default=lambda a:a.item())+"\n")
    tmp.replace(out)
    print(report["status"],report["blocks"],"mismatches",report["mismatches"],
          "registered",report["formal_claims"],"all_previous_checked",
          report["provenance"]["all_previous_checked"])
    for tag,row in report["focus"].items():
        print(PRIMARY,tag,"conditional gain",row["gained"],"common",row["common"],
              "within",row["within"],"failed",row["candidate_failed"],row["base_failed"])
    if report["status"]!="ok":
        raise SystemExit(1)


if __name__=="__main__":
    main()
