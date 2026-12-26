"""Descriptive diagnostics of the original AB2 attempts only. No trajectory generation."""
import cmath
import csv
import json
import math

import numpy as np

from audit import DATA, verify, read, require

H, N, K = .000125,1024,511


def frozen_gain(cfl):
    """AB2 transport with implicit drag and CN diffusion, at a corner wavevector."""
    q = 2*K*K
    frequency = 2*math.pi*K/N*cfl
    a = 1+H*(.1+.5*q/20000.)
    b = 1-H*.5*q/20000.-1.5j*frequency
    d = cmath.sqrt(b*b+2j*a*frequency)
    return max(abs((b+d)/(2*a)),abs((b-d)/(2*a)))


def critical():
    x,y = 0.,.3
    for _ in range(80):
        mid = .5*(x+y)
        if frozen_gain(mid)>1.:
            y = mid
        else:
            x = mid
    return .5*(x+y)


def analyze(frame):
    name = f"{frame:02d}-dns"
    summary = verify(name)
    log = read(DATA/(name+".json"))
    with np.load(DATA/(name+".npz"),allow_pickle=False) as f:
        z = f["native_spectra"][:,1]
    rows = []
    for j,r in enumerate(log["trace"]):
        n,c = r["native"],r["filtered"]
        rows.append(dict(frame=frame,t=r["t"],step=r["step"],native_Z=n["enstrophy"],
                         filtered_Z=c["enstrophy"],outer_Z_fraction=n["outer_Z_fraction"],
                         Z_r_ge_650=z[j,650:].sum()/z[j].sum(),
                         largest_Z_shell=int(np.argmax(z[j])),
                         max_abs=n["max_abs"],max_spectral_peak=r["max_spectral_peak"],
                         native_cfl=n["cfl"],frozen_gain=frozen_gain(n["cfl"])))
    if log["status"]=="spectral peak nonfinite or above 1e4":
        require(rows[-1]["step"]<log["attempted"]<=log["executed"]==rows[-1]["step"]+log["gap"],
                "unexpected failure interval")
    summary.update(executed=log["executed"],first_bad_t=H*log["attempted"]
                   if log["status"]!="complete" else None,final_sample=rows[-1],
                   max_frozen_gain=max(r["frozen_gain"] for r in rows),
                   samples_gain_above_one=sum(r["frozen_gain"]>1 for r in rows),
                   max_abs_budget_defect=log["max_abs_budget_defect"],
                   maximum_outer_fraction=max(r["outer_Z_fraction"] for r in rows),
                   wall_s=log["wall_s"],total_wall_s=log["total_wall_s"])
    return summary,rows


def main():
    summaries,rows = [],[]
    for frame in (0,9,19):
        s,r = analyze(frame)
        summaries.append(s)
        rows.extend(r)
    with (DATA/"ab2_samples.csv").open("w",newline="") as f:
        out = csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    c = critical()
    results = dict(h=H,wave_corner=K,frozen_critical_cfl=c,
                   frozen_critical_speed=c*2*math.pi/(H*N),runs=summaries)
    (DATA/"ab2_summary.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
