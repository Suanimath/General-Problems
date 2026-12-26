"""Auxiliary frozen-advection check on logged RK4 states, including grid interpolation."""
import argparse
import csv
import math

import numpy as np

from inspect_records import (DATA, CHECKS, LARGE, PROBE, load_archive, verify, require, close)


def shell_weights(n):
    # Only strict modes. Reflections imply sum (k.d)^2 = sum q / 2 on each shell.
    k = np.arange(1-n//2,n//2,dtype=np.float64)
    q = k[:,None]**2+k[None,:]**2
    return np.bincount(np.rint(np.sqrt(q)).astype(int).ravel(),q.ravel())


def velocity_correction(z,weights,n):
    return (math.pi/n)**2*np.sqrt(z[:len(weights)]*weights).sum()


def evaluate(name,check=True):
    if check:
        verify(name)
    info,_,arrays = load_archive(name)
    n = info["n"]
    h = info["dt"]
    weights = shell_weights(n)
    z = arrays["native_spectra"][:,1]
    require(n==1024 and math.sqrt(2)*(n/2-1)<724 and (.1+724**2/20000)*h<=.014,"rectangle")
    results = []
    for r,shell in zip(info["trace"],z,strict=True):
        require(not shell[len(weights):].any(),"nonzero beyond strict support")
        v = r["native"]["vmax"]
        correction = velocity_correction(shell,weights,n)
        sigma = 724*h*v
        close(sigma,r["native"]["sigma"],"sampled speed")
        upper = 724*h*(v+correction)
        results.append(dict(name=name,frame=info["frame"],dt=h,step=r["step"],t=r["t"],
                            node_speed=v,interpolation_bound=correction,sigma_node=sigma,
                            sigma_bound=upper,margin=math.sqrt(8)-upper,
                            sufficient_at_snapshot=int(upper<=math.sqrt(8))))
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--require-all",action="store_true")
    opts = p.parse_args()
    rows = []
    for name in (*CHECKS,PROBE,*LARGE):
        if opts.require_all or name in CHECKS or (DATA/(name+".complete.json")).exists():
            items = evaluate(name)
            print(name,len(items),"largest sigma bound",max(r["sigma_bound"] for r in items),
                  "uncovered",sum(not r["sufficient_at_snapshot"] for r in items))
            rows.extend(items)
    with (DATA/"stability.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
