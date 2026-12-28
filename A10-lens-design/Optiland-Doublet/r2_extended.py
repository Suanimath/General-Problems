"""Append qualifying literal catalogue rows to the in-memory search list.

The original glass.json and all original numeric identifiers are unchanged.
This launcher only augments our own Python search array. Official material
resolution always uses its native, immutable library.
"""
import base as b
import json
import numpy as np
from pathlib import Path
import runpy
import sys


def extend():
    src=json.loads(Path("runs/r2_qualify.json").read_text())["frozen_n_and_k"]
    start=len(b.names)
    fresh={name:triple for name,triple in src.items()if name not in b.names}
    if fresh:
        b.names.extend(fresh)
        b.catalog.update(fresh)
        b.G=np.vstack([b.G,np.array(list(fresh.values()))])
    b.N=b.G[:,1];b.V=(b.N-1)/(b.G[:,0]-b.G[:,2]);b.S=(b.N-b.G[:,2])/(b.G[:,0]-b.G[:,2])
    b.ok=np.union1d(b.ok,np.array([b.names.index(label)for label in src],dtype=int))
    b.unique=b.ok[np.unique(b.G[b.ok],axis=0,return_index=True)[1]]
    return np.array([b.names.index(label)for label in src])


if __name__=='__main__':
    extend()
    sys.argv=sys.argv[1:]
    assert sys.argv[0].startswith("r2_") and sys.argv[0].endswith(".py")
    runpy.run_path(sys.argv[0],run_name="__main__")
