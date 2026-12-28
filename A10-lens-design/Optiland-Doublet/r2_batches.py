"""Run named GPU stages in sequence under one pre-existing short lock.

Each stage corresponds to an independently reproducible CLI. Do not start
a later stage if the earlier one consumed most of this lock's time budget.
"""
import time
import sys
from pathlib import Path
from r2_extended import extend
extend()
import cupy as cp
from duty import pace
from endpoint_seeds import memory


def work(actions):
    start=time.monotonic()
    for task in actions:
        before=time.monotonic()-start
        expected=dict(finite=38,chromatic=29,silica=27,relax=18,project=35)
        if before+expected[task]>97.:
            print("time held",before,"postponed",task)
            return
        print("stage",task)
        if task=="finite":
            from r2_fcscan import scan
            scan("r2frozen",40271,42,[0,1,2,3,4,5,6,8,10,11,12,13,14,15,26,27,28,29])
        elif task=="relax":
            from r2_relax import execute
            execute("r2latent")
        else:
            from r2_search import refine
            src,dst=dict(chromatic=("r2frozen","r2fcfit"),
               silica=("r2silicastart","r2silicafit"),project=("r2latent","r2latentfit"))[task]
            refine(src,dst)
        pace(cp)
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
        print("elapsed",round(time.monotonic()-start,2),"seconds")
        memory(task)


if __name__=="__main__":
    work(sys.argv[1:])
