"""Prepare only canonical initial states in an offline JAX CPU process."""
from argparse import ArgumentParser
from pathlib import Path
import jax
import numpy as np
from spec import reference_path,config,manifest,data_id,dump,crc,GRIDS,SEEDS
from vendor_check import Mosaic


def prepare(upstream,out,cache):
    api=Mosaic(upstream)
    if jax.__version__!="0.12.1" or api.device.platform!="cpu":
        raise ValueError("use the JAX 0.12.1 CPU harness for initial-state resampling")
    for p in (out,cache):
        p.mkdir(parents=True,exist_ok=True)
        if any(p.iterdir()):
            raise FileExistsError(p)
    p=reference_path(upstream)
    ids={}
    with np.load(p,allow_pickle=False) as data:
        for s in SEEDS:
            # No target entries are selected in this process.
            field=data[f"initial_{s}"]
            ids[str(s)]=dict(raw=data_id(field),grids={})
            for n in GRIDS:
                a=api.initial(field,n)
                if a.shape!=(n,n,1,2) or a.dtype!=np.float32 or not np.isfinite(a).all():
                    raise ValueError("invalid initial state")
                q=cache/f"v0-{n}-{s}.npy"
                np.save(q,a,allow_pickle=False)
                ids[str(s)]["grids"][str(n)]=dict(array=data_id(a),file=crc(q))
    dump(out/"inputs.json",dict(ids=ids,jax=jax.__version__,numpy=np.__version__,
                                config=config(),code=manifest()))


if __name__=="__main__":
    p=ArgumentParser()
    for key in ("upstream","out","cache"):
        p.add_argument(key,type=Path)
    prepare(**vars(p.parse_args()))
