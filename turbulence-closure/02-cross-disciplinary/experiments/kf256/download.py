"""Fetch Yi He's public test file for KF256 (CC BY 4.0).

The fixed archive checksum is verified before the file gets its final name.
No velocity or vorticity values are interpreted in this module.
"""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import shutil

URL="https://zenodo.org/api/records/14801580/files/v_vort_test.npy/content"
NAME="v_vort_test.npy"
SIZE=3932160128
DIGEST="279615153b2b637ddf6909f03155c485"
STEP=32*1024**2


def verify(path):
    if path.stat().st_size!=SIZE:
        raise IOError("wrong file size")
    md5=hashlib.md5(usedforsecurity=False)
    sha=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024**2),b""):
            md5.update(block)
            sha.update(block)
    if md5.hexdigest()!=DIGEST:
        raise IOError("file differs from Zenodo record 14801580")
    return sha.hexdigest()


def obtain(root):
    root.mkdir(parents=True,exist_ok=True)
    path=root/NAME
    if path.exists():
        return verify(path)
    scratch=path.with_suffix(".npy.part")
    pos=scratch.stat().st_size if scratch.exists() else 0
    if pos>SIZE or shutil.disk_usage(root).free<SIZE-pos+128*1024**2:
        raise IOError("invalid partial download or insufficient space")
    with tempfile.TemporaryDirectory(dir=root) as t:
        piece=Path(t)/"slice"
        hdr=Path(t)/"header"
        while pos<SIZE:
            hi=min(SIZE,pos+STEP)-1
            length=hi-pos+1
            subprocess.run(["curl","-fsSL","--retry","8","--retry-all-errors",
                            "--retry-delay","15","--connect-timeout","20","--max-time","260",
                            "-D",str(hdr),"--max-filesize",str(length),
                            "--range",f"{pos}-{hi}",URL,"-o",str(piece)],check=True)
            expected=f"content-range: bytes {pos}-{hi}/{SIZE}"
            if expected not in hdr.read_text().lower().splitlines() or piece.stat().st_size!=length:
                raise IOError("invalid data range")
            with piece.open("rb") as src,scratch.open("ab") as dst:
                if dst.tell()!=pos:
                    raise IOError("partial file modified concurrently")
                shutil.copyfileobj(src,dst)
            pos=hi+1
            print(pos,SIZE,flush=True)
    sha=verify(scratch)
    os.replace(scratch,path)
    return sha


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    args=p.parse_args()
    print(NAME,obtain(args.root))
