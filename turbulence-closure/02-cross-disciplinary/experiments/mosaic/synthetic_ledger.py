"""Test the entire recording and scoring contract without using any real benchmark field."""
from argparse import ArgumentParser
from pathlib import Path
import tempfile
import numpy as np
from vendor_check import Mosaic
import inputs
import evaluate
import ledger
from method import synthetic
from spec import (GRIDS,END,SEEDS,BASES,REPEATS,order,crc,data_id,save,dump,
                  file_name,names,table)


def main(upstream):
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        api=Mosaic(upstream)
        out=root/"out"
        cache=root/"cache"
        p=root/"fabricated.npz"
        source=dict(horizon_times=np.arange(1,END+1,dtype=float))
        for seed in SEEDS:
            a=synthetic(128,seed)
            source[f"initial_{seed}"]=a
            source[f"truth_{seed}"]=np.stack([api.initial(a,64)]*END)
        np.savez(p,**source)
        inputs.reference_path=evaluate.reference_path=lambda *_:p
        inputs.prepare(upstream,out,cache)
        dump(out/"hardware.json",dict(versions={"jax":"0.10.0"},inputs=crc(out/"inputs.json")))
        for n in GRIDS:
            files={}
            timeline=[]
            ids={}
            for r in range(REPEATS+1):
                for seed in SEEDS:
                    v=np.load(cache/f"v0-{n}-{seed}.npy")
                    for pos,key in enumerate(order(n,r,seed)):
                        f=file_name(n,seed,key)
                        if not r:
                            snapshots=np.stack([v*np.float32(1.+8./n)]*END)
                            if key=="plain" and n==32 and seed==6:
                                snapshots[2:]=np.nan
                            np.save(cache/f,snapshots)
                            files[f]=crc(cache/f)
                            ids[f]=data_id(snapshots)
                        timeline.append(dict(grid=n,repeat=r,seed=seed,slot=pos,solver=key,
                                input=data_id(v),output=ids[f],wall_s=n*.001,
                                plan_s=None if key in BASES else
                                    (.01 if r==0 and seed==SEEDS[0] else 0.),
                                identical=True,finite=not (key=="plain" and n==32 and seed==6)))
            timing=out/f"times-{n}.csv"
            save(timing,timeline)
            dump(out/f"seal-{n}.json",dict(files=files,times=crc(timing),calls=len(timeline)))
        keys=["inputs.json","hardware.json"]+[f"seal-{n}.json" for n in GRIDS]
        dump(out/"complete.json",{f:crc(out/f) for f in keys})
        evaluate.score(upstream,out,cache)
        assert len(table(out/"runs.csv"))==len(GRIDS)*len(SEEDS)*len(names())
        assert len(table(out/"solver.csv"))==len(names())
        assert all(r["passed"]=="True" for r in table(out/"solver.csv"))
        assert sum(r["failed"]=="True" for r in table(out/"runs.csv"))==1
        assert all(abs(float(r["order"])-1.)<1.e-4 for r in table(out/"solver.csv"))
        with (out/"times-32.csv").open("a") as f:
            f.write("altered")
        try:
            ledger.validate(out)
        except ValueError:
            pass
        else:
            raise ArithmeticError("tampering not detected")
        print("Synthetic assessment and tamper check passed.")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("upstream",type=Path)
    main(**vars(p.parse_args()))
