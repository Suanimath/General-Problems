"""Read-only verification for published, atomically replaced local checkpoints."""
from pathlib import Path
import argparse
import json
import numpy as np
from audit import DATA, read, require, array_id, close


def inspect(work,frame):
    folder = work/"reference50"/f"frame_{frame:02d}"
    path = folder/"resume.npz"
    with np.load(path,allow_pickle=False) as c:
        h = json.loads(c["header"].tobytes().decode())
        info = h["log"]
        w,a,m = c["w"],c["history"],c["monitor"]
        require(array_id(w)==h["state_id"]==info["trace"][-1]["native_id"]
                and array_id(a)==h["history_id"] and array_id(m)==h["monitor_id"],
                "changed arrays in checkpoint")
        require(read(folder/"input.json")["id"]==info["id"] and info["frame"]==frame
                and info["signature"]==read(DATA/"validation.json")["signature"],
                "wrong input or software")
        require(m[0]==info["executed"]==info["attempted"]==info["trace"][-1]["step"]
                and m[0]%20000==0 and m[1]==2**63-1 and info["status"]=="running",
                "invalid step, failure or status in checkpoint")
        require(w.shape==a.shape==(1024,513) and w.dtype==a.dtype==np.complex128
                and np.isfinite(w).all() and np.isfinite(a).all(),"invalid restart state")
        k = len(info["trace"])
        require(k==1+int(m[0])//2000 and c["spectra"].shape==c["visible_spectra"].shape==(k,2,92)
                and c["native_spectra"].shape==(k,2,725),"truncated spectra")
    close(float(np.sqrt(m[2:].view(float)[0])),info["trace"][-1]["max_spectral_peak"],"spectral monitor")
    for key,tag in (("filtered","field_id"),("visible","visible_id")):
        values = np.load(folder/(key+".npy"),mmap_mode="r",allow_pickle=False)
        require(all(array_id(values[i])==row[tag] for i,row in enumerate(info["trace"])),
                "corrupted sampled state")
    return dict(frame=frame,step=int(m[0]),t=info["trace"][-1]["t"],stored_samples=k,
                gpu_s=info["gpu_s"],total_wall_s=info["total_wall_s"],
                native_cfl=max(r["native"]["cfl"] for r in info["trace"]),
                defect=max(abs(r["budget"][key+"_defect"]) for r in info["trace"][1:]
                           for key in ("E","Z")))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work",type=Path)
    parser.add_argument("frame",type=int,choices=[0,9,19])
    a = parser.parse_args()
    print(inspect(a.work,a.frame))
