"""Additional experiment. Reuse the pre-registered production code in a separate process."""
from dataclasses import asdict
from pathlib import Path
import csv
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
TRANSPORT = ROOT.parent/"transport"
sys.path.insert(0,str(TRANSPORT))
import contract as common
from contract import Group, SEED, digest, array_id
from competition import initial
from source import iter_trajectories, verified_info

# Group 3 uses the same seed policy as the first three, with a fresh order.
C = Group("reserve","kf","train",64,0,30,499,99)
LOCK = ROOT/"locked"/"reserve.json"
if C not in common.GROUPS:
    common.GROUPS += (C,)
if common.GROUPS.index(C)!=3 or SEED!=2026122611:
    raise ValueError("changed time order")
REQUIRED = ("ngm6","jh")


def authorized():
    from proposals import registry
    cfg = json.loads(LOCK.read_text())
    if (cfg!=registry() or cfg["group"]!=asdict(C) or cfg["seed"]!=SEED or
        tuple(cfg["comparators"][:2])!=REQUIRED or cfg["primary"] in cfg["comparators"]):
        raise ValueError("plan differs from the frozen specification")
    jobs = {p["tag"]:common.restore_spec(p) for p in cfg["jobs"]}
    if (len(jobs)!=len(cfg["jobs"]) or any(j.src!="kf" for j in jobs.values()) or
        not {cfg["primary"],"band",*cfg["comparators"],*cfg["detail"]}<=jobs.keys() or
        cfg["primary"] not in cfg["detail"]):
        raise ValueError("invalid method list")
    return jobs,cfg


def check_duplicates(batch,prior):
    """Raw bit copies and filtered input collisions are counted separately."""
    seen = {}
    marks = []
    for label, data in [*prior, ("reserve", batch)]:
        for r in data:
            i = r["trajectory"]
            for key in ("raw","input"):
                identity = key,r[key]
                if label=="reserve":
                    for case,old in seen.get(identity,[]):
                        marks.append(dict(trajectory=i,field=key,other=case,index=old))
                seen.setdefault(identity,[]).append((label,i))
    return marks


def previous(work):
    with (ROOT.parent/"kf256"/"data"/"short_tracks.csv").open(newline="") as f:
        test = [dict(trajectory=int(r["trajectory"]), raw=r["raw"],input=r["input"])
                 for r in csv.DictReader(f) if (r["n"],r["steps"],r["origin"],r["model"])
                                                ==("64","190","0","bare")]
    pressure = ROOT.parent/"sweep"/"results"/"pressure"/"run.json"
    extra = json.loads(pressure.read_text())["ids"]
    dev = work/"kf"/"dev-first"/"frames-000.raw"
    raw = np.fromfile(dev,dtype="<f4",count=256**2).reshape(1,1,256,256)
    from dataclasses import replace
    _, first = initial(raw,replace(C,count=1))
    if (first[0]["raw"]!="712bfc0d44913e590a501018ab35f02ddb501238cdb042e8453ad04401103548"
            or [r["trajectory"] for r in test]!=list(range(30))
            or [r["trajectory"] for r in extra]!=list(range(1,40))):
        raise ValueError("invalid comparison material")
    return [("test",test),("validate",first+extra)]


def load_frames(stream,expected,c=C):
    """A single sequential pass. Discard every future at this stage."""
    stack = []
    for i,a in stream:
        if (i!=len(stack) or a.shape!=(1+c.horizon,256,256) or a.dtype!="<f4"
                or array_id(a[0])!=expected["initial_sha256"][i]):
            raise ValueError("inconsistent trajectory")
        stack.append(a[0].copy())
    if len(stack)!=c.count:
        raise ValueError("wrong batch size")
    return np.stack(stack)[:,None]


def write_j(path,v):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(v,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def prepare(work,spool,folder):
    authorized()
    folder.mkdir(exist_ok=True,parents=True)
    if any(folder.iterdir()):
        raise FileExistsError(folder)
    meta = verified_info(work,spool)
    stack = load_frames(iter_trajectories(work,spool),meta)
    w,ids = initial(stack,C)
    np.save(folder/"input.npy",w,allow_pickle=False)
    state = dict(ids=ids,input=array_id(w),source=meta["npy_sha256"],plan=digest(LOCK),
                 groups_compared={"test":30,"validate":40},
                 duplicates=check_duplicates(ids,previous(work)))
    write_j(folder/"starts.json",state)
    launch_fields(folder,C)
    print("inputs sealed",len(w),"duplicate fields",len(state["duplicates"]),flush=True)


def launch_fields(folder,c):
    """This function is the only data loader bound to the forecasting program."""
    if c!=C:
        raise ValueError("unknown group")
    report = json.loads((folder/"starts.json").read_text())
    w = np.load(folder/"input.npy",allow_pickle=False)
    ids = report["ids"]
    if (report["plan"]!=digest(LOCK) or w.dtype!="<c16" or w.shape!=(c.count,c.n,c.n//2+1)
            or not np.isfinite(w).all() or [r["trajectory"] for r in ids]!=list(c.ids())
            or array_id(w)!=report["input"] or any(array_id(a)!=r["input"] for a,r in zip(w,ids))
            or len(report["source"])!=64):
        raise ValueError("invalid input pack")
    return w,ids,report["source"]


class OrderedStream:
    """Bounded-memory sequential indexing for the original observation operator."""
    def __init__(self,stream):
        self.iterator=iter(stream)
        self.count=0

    def __getitem__(self,i):
        if i!=self.count:
            raise IndexError("out of order")
        seq,data=next(self.iterator)
        if seq!=i:
            raise ValueError("wrong archive member")
        self.count+=1
        return data

    def finish(self,c=C):
        # Advancing past the final yield completes archive checks in the decoder.
        if self.count!=c.count or next(self.iterator,None) is not None:
            raise ValueError("extra or missing member")
