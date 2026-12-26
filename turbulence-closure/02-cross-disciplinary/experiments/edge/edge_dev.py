"""Validation trajectory zero only, same 16 origins as the independent sweep pilot."""
import argparse
import os
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"sweep"))
from sweep_dev import ORIGINS,series,run_trial,compile_all,cp
from schedule import Trial,save,read
from contour import gain


def plans():
    tests=[]
    def edge(name,k,tail=1.,atten=0.,model="balance",family="cn",pulse=0,**kw):
        tests.append(Trial(name,model,k,family,pulse=pulse,tail=tail,edge=True,atten=atten,**kw))
    for k in (48,64,96):
        pulse=6 if k<96 else 0
        for c in (.5,1.,1.5):
            for b in (0.,.4):
                edge(f"edge_{k}_{c}_{b}",k,c,b,pulse=pulse)
        for m in ("fast","line"):
            for c in (.5,1.):
                edge(f"{m}_{k}_{c}",k,c,model=m,pulse=pulse)
        for a in (1.35,1.63,2.,2.5):
            tests.append(Trial(f"jh_{k}_{a}","jh",k,"cn",pulse=pulse,jh_gain=gain(a)))
        tests.append(Trial(f"fast_{k}","fast",k,"cn",pulse=pulse))
        tests.append(Trial(f"ngm6_{k}","ngm6",k,"cn",pulse=pulse))
    for k in (96,128,160):
        pulse=6 if k<160 else 0
        for c in (.5,1.,1.5):
            for b in (0.,.4):
                edge(f"two_{k}_{c}_{b}",k,c,b,pulse=pulse,family="sweep")
        for a in (1.63,2.):
            tests.append(Trial(f"two_jh_{k}_{a}","jh",k,pulse=pulse,jh_gain=gain(a)))
        for m in ("fast","line"):
            edge(f"two_{m}_{k}",k,.5,model=m,pulse=pulse,family="sweep")
        edge(f"two_no_{k}",k,family="sweep",pulse=pulse,protect=False)
    # Added controls span plausible stability transitions for the raw scheme.
    for k in (56,72,80,88):
        for m in ("ngm6","jh","balance"):
            tests.append(Trial(f"raw_{m}_{k}",m,k,"cn",tail=1.,edge=m=="balance"))
    if len(tests)!=len(set(j.tag for j in tests)):
        raise ValueError("duplicate trials")
    np.random.default_rng(26122618).shuffle(tests)
    return tests


def main(root,out,resume):
    ref=series(root,64,ORIGINS,30)
    compile_all()
    tests=plans()
    rows=read(out) if resume else []
    if (not resume and out.exists()) or [r["tag"] for r in rows]!=[j.tag for j in tests[:len(rows)]]:
        raise ValueError("prior results or incorrect resume order")
    for j in tests[len(rows):]:
        r=run_trial(j,ref,30,6)
        rows.append(r)
        save(out,rows)
        print(len(rows),j.tag,*(r[k] for k in ("wall_s","failures","projects","all_log",
                "initial_field","quiet_log")),flush=True)
        cp.get_default_memory_pool().free_all_blocks()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--resume",action="store_true")
    main(**vars(p.parse_args()))
