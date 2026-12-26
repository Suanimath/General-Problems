"""Inventory source files and detect exact frame duplicates across used splits."""
import argparse
import csv
from hashlib import file_digest
from itertools import combinations
from pathlib import Path
import zlib
import h5py
import numpy as np
from assess import raw_digest
from fields import case_samples,SIZES
from summarize import read,save


def inventory(root,out):
    out.mkdir(parents=True,exist_ok=True)
    files=[]; frames=[]
    for split,cases in [("train",(1,3)),("test",range(1,5))]:
        for c in cases:
            p=root/f"Case{c}-{split}.mat"
            with h5py.File(p) as f:
                shape="x".join(map(str,f["Omega"].shape))
            with p.open("rb") as f:
                sha=file_digest(f,"sha256").hexdigest()
            with p.open("rb") as f:
                crc=0
                for a in iter(lambda:f.read(2**20),b""):
                    crc=zlib.crc32(a,crc)
            files.append(dict(name=p.name,hdf5_shape=shape,bytes=p.stat().st_size,
                              member_crc32=f"{crc:08x}",sha256=sha))
            print(p.name,shape,sha,flush=True)
            seen={}
            for j,w in case_samples(root,c,split,range(100 if split=="train" else 20)):
                sha=raw_digest(w)
                frames.append(dict(case=c,split=split,index=j,raw_sha256=sha))
                seen[sha]=j
            print(f"{len(seen)} unique",flush=True)
    save(out/"datafiles.csv",files)
    save(out/"fingerprints.csv",frames)


def check(meta,source):
    mapping=read(meta/"fingerprints.csv")
    ids={(row["case"],row["split"],row["index"]):row["raw_sha256"] for row in mapping}
    if len(ids)!=280:
        raise ValueError("missing data")
    pairs=[(x,y) for x,y in combinations(ids,2) if ids[x]==ids[y]]
    for x,y in pairs: print("exact duplicate",x,y)
    signed=set()
    for path in list((source/"development").glob("case*-train.csv"))+list((source/"test").glob("case*-test.csv")):
        for r in read(path):
            key=(r["case"],r["split"],r["index"])
            if r["raw_sha256"]!=ids[key]:
                raise ValueError((path,key,"input mismatch"))
            signed.add(key)
    if len(signed)!=96:
        raise ValueError("missing development/test records")
    print("Checked 96 scored inputs and",len(ids),"source frames. Duplicate pairs:",len(pairs))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("meta",type=Path)
    p.add_argument("--inventory",type=Path)
    p.add_argument("--check",type=Path)
    a=p.parse_args()
    if a.inventory:
        inventory(a.inventory,a.meta)
    if a.check:
        check(a.meta,a.check)
