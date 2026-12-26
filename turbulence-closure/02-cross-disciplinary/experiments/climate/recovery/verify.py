"""Verify the completed time ledger prefix across a resumption, never access truth."""
import csv
import hashlib
import json
from pathlib import Path
from argparse import ArgumentParser


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def verify(snapshot,path,cache=None):
    index=json.loads(snapshot.read_text())
    plan=json.loads((path/"run.json").read_text())
    d=index["done"]
    t=plan["condition"]["block"]*d
    actual=rows(path/"times.csv")
    if (set(index["states"])!={j["tag"] for j in plan["jobs"]}
            or len(index["times"])!=len(index["states"])*d
            or len(actual)<len(index["times"])):
        raise ValueError("missing pre-restart records")
    for v,w in zip(index["times"],actual[:len(index["times"])],strict=True):
        if {k:str(q) for k,q in v.items()}!=w:
            raise ValueError("time record changed")
    if cache is not None:
        for m,h in index["states"].items():
            f=cache/f"{m}-{d//4%2}.npz"
            if hashlib.sha256(f.read_bytes()).hexdigest()!=h:
                raise ValueError(("changed snapshot",m))
    extra=rows(path/f"setup-resume{d}.csv")
    if len(extra)!=len(index["states"]) or len({r["tag"] for r in extra})!=len(extra):
        raise ValueError("missing resumption costs")
    print(snapshot.name,"completed intervals",t,"members",len(index["states"]),"rows",len(index["times"]),
          "wall",sum(r["wall_s"] for r in index["times"]),
          "new plan",sum(float(r["setup_s"]) for r in extra))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--cache",type=Path)
    a=p.parse_args()
    here=Path(__file__).resolve().parent
    verify(here/"steady64-H100.json",here.parent/"results/steady64",a.cache)
