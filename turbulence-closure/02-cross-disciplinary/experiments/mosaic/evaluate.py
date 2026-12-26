"""Replay precomputed outputs through the exact Mosaic forward experiment and scoring CLI."""
from argparse import ArgumentParser
from pathlib import Path
import jax
import numpy as np
from vendor_check import Mosaic
from spec import (SEEDS,GRIDS,END,MEASURE,BASES,REPEATS,read,crc,dump,reference_path,
                  data_id,names,file_name)
from ledger import validate,checked_metrics,emit


class Replay(Mosaic):
    """Feed the timed numerical solutions to the original evaluator. No re-integration."""
    def prepare(self,model):
        if model not in BASES:
            raise ValueError("unknown canonical velocity interface")

    def _apply(self,model,inputs):
        v=inputs["v0"]
        n=len(v)
        seed=self.by_digest[n,data_id(v)]
        if (inputs["steps"]!=4*inputs["snapshot_every"] or
                inputs["snapshot_every"]!=100*n//MEASURE or
                inputs["dt"][0]!=np.float32(.01*MEASURE/n)):
            raise ValueError("different CFL")
        self.visits.add((n,seed))
        return {"snapshots":self.outputs[n,seed]}


def score(upstream,out,cache):
    lookup=validate(out)
    api=Replay(upstream)
    if jax.__version__!="0.12.1" or api.device.platform!="cpu":
        raise RuntimeError("official CPU scoring requires JAX 0.12.1")
    with np.load(reference_path(upstream),allow_pickle=False) as src:
        truth={k:src[k] for k in src.files}
    api.by_digest={(n,lookup[names()[0],n,s,0]["input"]):s for n in GRIDS for s in SEEDS}
    arrays={f"target_{s}":truth[f"truth_{s}"] for s in SEEDS}
    scores={}
    seals={n:read(out/f"seal-{n}.json")["files"] for n in GRIDS}
    checks={}
    for name in names():
        api.outputs={}
        api.visits=set()
        for n in GRIDS:
            for s in SEEDS:
                f=file_name(n,s,name)
                path=cache/f
                if crc(path)!=seals[n][f]:
                    raise ValueError("changed raw prediction")
                state=np.load(path,allow_pickle=False)
                if data_id(state)!=lookup[name,n,s,0]["output"]:
                    raise ValueError((f,"different raw output"))
                api.outputs[n,s]=state
                obs=api.score(state,truth[f"truth_{s}"])
                coarse=np.stack([api.resample(z,MEASURE) for z in state])
                arrays[f[:-4]]=coarse
                scores[f]=dict(id=data_id(state),coarse=data_id(coarse),**obs)
        # All endpoints use the identical canonical grid, forcing and time steps.
        # For a new endpoint 'exponax' is only the schema used to check input identity.
        rec=api.forward(name if name in BASES else "exponax",truth)
        if len(api.visits)!=len(GRIDS)*len(SEEDS):
            raise RuntimeError("missing seed in official forward replay")
        q=checked_metrics(scores,lookup,name,0)
        for a,b in zip(rec["runs"],q["runs"],strict=True):
            if a["grid"]!=b["grid"] or a["median_errors"]!=b["median_errors"]:
                raise ArithmeticError("different error at a grid")
            for v,w in zip(a["per_seed"],b["per_seed"],strict=True):
                if any(v[k]!=w[k] for k in ("seed","failure","errors")):
                    raise ArithmeticError("different original forward results")
            if api.seconds_per_time(b["per_seed"])!=b["seconds_per_time"]:
                raise ArithmeticError("warm-up exclusion differs")
        if (rec["error"]!=q["error"] or abs(rec["order"]-q["order"])>1.e-12):
            raise ArithmeticError("original refinement estimates differ")
        checks[name]=api.check(q) is None
        print(name,"pass",checks[name],"order",q["order"],"error",q["error"],flush=True)
    costs=[]
    for r in range(REPEATS+1):
        trial={name:checked_metrics(scores,lookup,name,r) for name in names()}
        costs.append(api.cost(trial))
    np.savez_compressed(out/"scored_fields.npz",**arrays)
    dump(out/"assessment.json",dict(scores=scores,checks=checks,cost=costs,jax=jax.__version__,
                    fields=crc(out/"scored_fields.npz"),forecast=crc(out/"complete.json")))
    emit(out)


if __name__=="__main__":
    p=ArgumentParser()
    for key in ("upstream","out","cache"):
        p.add_argument(key,type=Path)
    score(**vars(p.parse_args()))
