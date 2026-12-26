"""Download only already designated validation byte ranges. Never parse any values."""
from argparse import ArgumentParser
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

URL="https://zenodo.org/api/records/14801580/files/v_vort_validate.npy/content"
FIRST=1
END=40
N=61
HEADER=128
BYTES=256*256*4
SIZE=HEADER+END*500*BYTES


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def obtain(root,expected=None):
    root.mkdir(parents=True,exist_ok=True)
    meta=dict(url=URL,bytes=SIZE,split="validate",ranges={})
    tmp=root/"index.tmp"
    if tmp.exists():
        meta=json.loads(tmp.read_text())
    elif (root/"index.json").exists():
        meta=json.loads((root/"index.json").read_text())
    expected=json.loads(expected.read_text()) if expected else None
    jobs=[("validation.header",0,HEADER)]+[
        (f"initial-{i:02d}.raw",HEADER+500*i*BYTES,N*BYTES) for i in range(FIRST,END)]
    with tempfile.TemporaryDirectory(dir=root) as d:
        for name,lo,n in jobs:
            out=root/name
            if not out.is_file() or out.stat().st_size!=n or (not expected and
                    (name not in meta["ranges"] or sha(out)!=meta["ranges"][name][2])):
                part=Path(d)/"data"
                hdr=Path(d)/"response"
                hi=lo+n-1
                subprocess.run(["curl","-fsSL","--retry","7","--retry-all-errors",
                             "--retry-delay","10","--connect-timeout","20","--max-time","240",
                             "-H","Accept-Encoding: identity","-D",str(hdr),"--range",f"{lo}-{hi}",
                             "--max-filesize",str(n),URL,"-o",str(part)],check=True)
                line=f"content-range: bytes {lo}-{hi}/{SIZE}"
                if part.stat().st_size!=n or line not in hdr.read_text().lower().splitlines():
                    raise IOError("server returned a different byte range")
                os.replace(part,out)
            if name=="validation.header":
                s=out.read_bytes()
                if (s[:10]!=b"\x93NUMPY\x01\x00v\x00" or ast.literal_eval(s[10:].decode().strip())
                        !=dict(shape=(40,500,256,256),descr="<f4",fortran_order=False)):
                    raise ValueError("unexpected validation set")
            data=[lo,n,sha(out)]
            if expected and expected["ranges"][name]!=data:
                raise ValueError((name,"changed bytes"))
            meta["ranges"][name]=data
            tmp.write_text(json.dumps(meta,sort_keys=True,indent=2)+"\n")
            print(name,*data,flush=True)
    if expected and expected!=meta:
        raise ValueError("unexpected validation archive")
    os.replace(tmp,root/"index.json")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--expected",type=Path)
    obtain(**vars(p.parse_args()))
