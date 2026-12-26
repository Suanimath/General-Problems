"""End-to-end archive and scoring smoke test with validation series zero only."""
from dataclasses import asdict,replace
from pathlib import Path
from argparse import ArgumentParser
import tempfile
import numpy as np
from campaign import case,COUNT,inputs,compile_modules,simulate,manifest,SRC,schedule
from development import validation
from score import convert,tables,read


def check(root,scratch):
    x=np.array([[validation(root,i+t) for t in range(5)] for i in range(COUNT)])
    compile_modules()
    c=replace(case("stress32"),horizon=4,block=1,burn=2)
    sha="validation-only"
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        out=Path(tmp)/"records"
        cache=Path(tmp)/"predictions"
        manifest(out,cache,sha,SRC,dict(condition=asdict(c),jobs=[asdict(j)
                         for j in schedule(c).values()]))
        w,ids,s=inputs(x,range(COUNT),0,c.n,c.cells)
        simulate(c,w,ids,s,out,cache)
        convert(x,sha,out,cache,c)
        tables(out,c)
        n=len(schedule(c))
        if len(read(out/"scores.csv"))!=(n+1)*COUNT:
            raise ArithmeticError("incomplete archive")
        print(n,"plans checked",flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    for k in ("root","scratch"):
        p.add_argument(k,type=Path)
    check(**vars(p.parse_args()))
