"""Use the authorized training frame for a cross-language check, not timing."""
import argparse
from pathlib import Path
from engine import Grid, MODES, compare
from solver import initial
from run import save_rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("lib",type=Path)
    p.add_argument("dns",type=Path)
    p.add_argument("out",type=Path)
    opt=p.parse_args()
    initial_state=Grid(128).project(initial(opt.dns))
    rows=[]
    for method in MODES:
        for steps in (500,35):
            dt=.0005 if steps==500 else .000125
            err=compare(opt.lib,method,initial_state,steps,dt)
            rows.append(dict(method=method,steps=steps,dt=dt,**err))
            print(method,steps,err,flush=True)
    opt.out.mkdir(parents=True,exist_ok=True)
    save_rows(opt.out/"train_check.csv",rows)
