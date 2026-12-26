"""Unique trajectory costs and observed activity windows, avoiding duplicate prefixes."""
from datetime import datetime
import argparse
import json
from pathlib import Path

from inspect_records import HERE,DATA,CHECKS,PROBE,LARGE,verify,read,require,digest,close


def overlap(x,y):
    end = min(datetime.fromisoformat(t["ended_utc"]) for t in (x,y))
    start = max(datetime.fromisoformat(t["started_utc"]) for t in (x,y))
    return max((end-start).total_seconds(),0.)


def compute(require_all=False):
    components = []
    sources = {}
    for name in (*CHECKS,PROBE,*LARGE):
        marker = DATA/(name+".complete.json")
        if not require_all and name not in CHECKS and not marker.exists():
            continue
        verify(name)
        sources[marker.name] = digest(marker)
        r = read(DATA/(name+".json"))
        episodes = r["episodes"] or [dict(source=name,started_utc=r["started_utc"],
                                            ended_utc=r["ended_utc"],from_step=0,
                                            to_step=r["executed"],gpu_s=r["gpu_s"],
                                            total_wall_s=r["total_wall_s"])]
        own = [p for p in episodes if p["source"]==name]
        reused = [p for p in episodes if p["source"]!=name]
        require(all(p in components for p in reused),"unrecognized reused interval")
        close(sum(p["gpu_s"] for p in reused),r.get("reused_gpu_s",0.),"reused event time")
        close(sum(p["total_wall_s"] for p in episodes),r["total_wall_s"],"episode time")
        require(sum(p["to_step"]-p["from_step"] for p in own)==r["executed"]-r.get("prefix_steps",0),
                "wrong prefix length")
        components.extend(own)
    extra = []
    for name in CHECKS:
        r = read(DATA/(name+".json"))
        extra.append(dict(source=name,kind="scalar",gpu_s=r["scalar"]["gpu_s"],
                          steps=r["scalar"]["steps"]))
        if r.get("restart"):
            extra.append(dict(source=name,kind="restart",gpu_s=r["restart"]["extra_gpu_s"],
                              steps=r["restart"]["graph_steps"]))
    nonlinear = DATA/"nonlinear_test.json"
    if nonlinear.exists():
        info = read(nonlinear)
        sources[nonlinear.name] = digest(nonlinear)
        for row in info["tests"]:
            extra.append(dict(source="nonlinear_test",kind="nonlinear",dt=row["dt"],
                              gpu_s=row["gpu_s"],steps=info["steps"],started_utc=row["started_utc"],
                              ended_utc=row["ended_utc"]))
    for i,a in enumerate(components):
        require(all(overlap(a,b)==0. for b in components[:i]),"overlapping episodes")
    original = HERE.parent/"data"/"activity.json"
    ab2 = read(original) if original.exists() else None
    if ab2 is not None:
        sources["../activity.json"] = digest(original)
    costs = {}
    for kind,items in (("dt_half",[r for r in components if r["source"].endswith("half")]),
                       ("dt_main",[r for r in components if not r["source"].endswith("half")]),
                       ("all",components)):
        time = sum(r["gpu_s"] for r in items)
        rhs = 4*sum(r["to_step"]-r["from_step"] for r in items)
        costs[kind] = dict(gpu_event_s=time,rhs=rhs,wall_s=sum(r["total_wall_s"] for r in items),
                           seconds_per_rhs=time/rhs,
                           host_overlap_ab2_s=sum(overlap(r,ab2) for r in items) if ab2 else None)
    costs["extra"] = dict(gpu_event_s=sum(r["gpu_s"] for r in extra),
                          rhs=4*sum(r["steps"] for r in extra))
    return dict(episodes=components,additional_checks=extra,costs=costs,archive_hashes=sources)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--require-all",action="store_true")
    report = compute(p.parse_args().require_all)
    (DATA/"cost.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report["costs"],indent=2))
