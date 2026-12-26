"""Independent slab digest validation of the frozen file order and exact duplicates."""
import argparse
import hashlib
from pathlib import Path

import h5py
import numpy as np

from blind import OUTPUT
from measure import write
from summarize import read_cases


def hashes(path):
    """Hash [y,x] records in order, without extracting or storing complete fields."""
    with h5py.File(path,"r") as f:
        ds = f["Omega"]
        n,ny,count = ds.shape
        assert n == ny
        digests = [hashlib.sha256() for _ in range(count)]
        for y0 in range(0, n, 64):
            data = ds[:,y0:y0+64,:]
            for j, digest in enumerate(digests):
                digest.update(np.ascontiguousarray(data[:,:,j].T, dtype="<f8"))
    return [d.hexdigest() for d in digests]


def verify(folder, out):
    cases = read_cases(out)
    all_tests = {}
    for case, rows in enumerate(cases, start=1):
        hashes_read = hashes(folder / f"Case{case}-test.mat")
        for idx, (value,row) in enumerate(zip(hashes_read,rows["FDNS"],strict=True)):
            assert row["frame_sha256"] == value
            all_tests.setdefault(value,[]).append(f"{case}.{idx}")
    train = []
    for case in (1,3):
        for i, value in enumerate(hashes(folder/f"Case{case}-train.mat")):
            train.append(dict(case=case,frame=i,sha256=value,
                              identical_test_frames="|".join(all_tests.get(value,[]))))
    write(out/"train_hashes.csv", train)
    print("Distinct test hashes",len(all_tests))
    print("Train hashes:",len(train),"matched",sum(bool(r["identical_test_frames"]) for r in train))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--out",type=Path,default=OUTPUT)
    args = p.parse_args()
    verify(args.folder,args.out)
