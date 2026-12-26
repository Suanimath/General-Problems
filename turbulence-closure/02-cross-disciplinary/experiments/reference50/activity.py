"""Archive AB2 activity and failed intervals. No state write or integration."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re

from audit import DATA, HERE, read, require, verify, digest


def document(work):
    raw = (work/"reference50"/"long.log").read_text()
    clean = raw.replace(str(HERE.resolve()),".").replace(str(work.resolve()),"$work")
    require("/home/" not in clean and "/tmp/" not in clean,"unexpected absolute path in log")
    stamps = re.findall(r"^\[(start|end)\] (\d{4}-\d\d-\d\dT[\d:.]+Z)",clean,re.M)
    require([x[0] for x in stamps]==["start","end"],"missing start/end markers")
    a,b = [datetime.fromisoformat(t) for key,t in stamps]
    require(a<b,"nonpositive interval")
    rows = []
    for j in (0,9,19):
        name = f"{j:02d}-dns"
        verify(name)
        info = read(DATA/(name+".json"))
        rows.append({k:info[k] for k in ("frame","attempted","executed","status","gpu_s","wall_s",
                                          "total_wall_s","diagnostic_s","checkpoint_s","setup_s")})
        rows[-1]["unobserved_steps"] = info["executed"]-info["trace"][-1]["step"]
        rows[-1]["unobserved_gpu_s"] = info["gpu_s"]-sum(r["interval_gpu_s"] for r in info["trace"][1:])
    errors = [r["frame"] for r in rows if r["status"]!="complete"]
    if errors:
        require(f"RuntimeError: incomplete trajectories {errors}" in clean,"missing failure summary")
    path = DATA/"progress.txt"
    path.write_text(clean)
    summary = dict(started_utc=stamps[0][1],ended_utc=stamps[1][1],elapsed_s=(b-a).total_seconds(),
                  invocation="taskset -c 4 nice -n 3 python -B -u run50.py --long --frames 0 9 19",
                  cuda_visible_devices="0",failed_frames=errors,
                  gpu_event_s=sum(r["gpu_s"] for r in rows),rhs=sum(r["executed"] for r in rows),
                  progress_sha256=digest(path),runs=rows)
    (DATA/"activity.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work",type=Path)
    print(json.dumps(document(parser.parse_args().work),indent=2))
