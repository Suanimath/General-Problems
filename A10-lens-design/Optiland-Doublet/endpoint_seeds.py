"""Construct the endpoint study on the CPU without retaining archives via row views."""
from pathlib import Path
import resource
import sys
import numpy as np


def memory(stage):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.
    print("peak host RSS MiB", stage, round(peak, 1), flush=True)
    if peak > 1400:
        raise MemoryError("stopped before the host memory budget")


def collect(cement):
    records = []
    seen = set()
    for tag in ("finalists", "projected_plane", "suite", "branchB", "branchA", "first"):
        with np.load(Path("models") / (tag + ".npz")) as src:
            Z, I, S, C = (src[key] for key in ("z", "i", "s", "c"))
        for j in np.argsort(C)[:8192]:
            z, i, s = Z[j], I[j], S[j]
            key = (s, *i)
            if s not in (0, 3, 10) or not C[j] < 3.0 or key in seen:
                continue
            if s != 3 and z[0] <= 0:
                continue
            seen.add(key)
            records.append((z.copy(), i.copy(), 10 if s != 3 else 11))
        memory(tag)
    if cement:
        with np.load("models/cc.npz") as src:
            Z, I, S = (src[key][::8].copy() for key in ("z", "i", "s"))
        for z, i, s in zip(Z, I, S):
            if s == 5 and z[0] > 0:
                s = 15
            elif s == 8:
                s = 16
            records.append((z.copy(), i.copy(), s))
    return list(map(np.stack, zip(*records)))


if __name__ == "__main__":
    z, i, s = collect("--cement" in sys.argv)
    print("trials", len(s), "mode_counts", np.unique(s, return_counts=True))
    assert z.shape == (len(s), 9) and i.shape == (len(s), 2)
    np.savez("models/endpoint_seeds.npz", z=z, i=i, s=s)
    memory("ready")
