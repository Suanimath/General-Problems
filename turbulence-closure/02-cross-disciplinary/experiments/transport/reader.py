"""Open the late observations only in the scoring process, after a forecast seal."""
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from contract import DT,HERE,KEYS,save,digest,array_id
from access import launch_fields
from competition import (FullGrid,summarize_native,raw_source,window,initial,
                         HEADER,BYTES,N,URL,SIZE)
from assess_sweep import observed,recovered,reduce_group
from metrics_long import describe
from score_extended import references


def tail_range(i,horizon):
    if not 1<=i<=39 or horizon!=241:
        raise ValueError("extra observation range")
    base=HEADER+(500*i+N-1)*BYTES
    return base,base+(horizon+2-N)*BYTES-1


def retrieve(i,horizon,prefix,temp):
    """One overlap frame checks the server offsets. Store no duplicate raw archive."""
    start,end=tail_range(i,horizon)
    with tempfile.TemporaryDirectory(dir=temp) as folder:
        out=Path(folder)/"tail.bin"
        header=out.with_suffix(".header")
        subprocess.run(["curl","-fsSL","--retry","8","--retry-all-errors",
              "--retry-delay","10","--connect-timeout","20","--max-time","300",
              "-H","Accept-Encoding: identity","-D",str(header),"--range",f"{start}-{end}",
              "--max-filesize",str(end-start+1),URL,"-o",str(out)],check=True)
        line=f"content-range: bytes {start}-{end}/{SIZE}"
        if (line not in header.read_text().lower().splitlines() or
                    out.stat().st_size!=end-start+1):
            raise IOError("unverified range")
        raw=np.memmap(out,mode="r",dtype="<f4",shape=(horizon+2-N,256,256))
        if (array_id(prefix[-1])!=array_id(raw[0]) or not np.isfinite(raw).all()):
            raise IOError("archive does not match the previously verified prefix")
        full=np.concatenate([prefix,raw[1:]])
        meta=dict(start=start,last=end,tail=digest(out),overlap=array_id(raw[0]))
        return full,meta


def additional(root,c,cache,out,full):
    """Keep one compressed sequence of spectra per reference to support a restart."""
    from dataclasses import replace
    src,_=raw_source(root/"kf",window("pressure"))
    folder=cache/"observed"
    folder.mkdir(exist_ok=True)
    spectra=[]
    moments=[]
    one=[]
    rows=[]
    official=HERE/"observations.json"
    expected=json.loads(official.read_text()) if official.is_file() else None
    for i in c.ids():
        p=folder/f"{i:02d}.npz"
        stamp=p.with_suffix(".json")
        if not stamp.exists():
            data,hashes=retrieve(i,c.horizon,src[i],folder)
            (u,v,w),[r]=observed({i:data},replace(c,first=i,count=1),full)
            del data
            np.savez(p,spectrum=u[:,0],moments=v[:,0],first=w[0])
            tmp=stamp.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(row=dict(**r,**hashes),file=digest(p)),
                                       sort_keys=True,allow_nan=False))
            tmp.replace(stamp)
        state=json.loads(stamp.read_text())
        r=state["row"]
        lo,hi=tail_range(i,c.horizon)
        if (r["trajectory"]!=i or digest(p)!=state["file"] or
            (r["start"],r["last"])!=(lo,hi) or r["overlap"]!=array_id(src[i][-1])):
            raise IOError("incorrect reference record")
        if expected and any(expected[str(i)][k]!=r[k] for k in expected[str(i)]):
            raise IOError("public archive or range changed")
        with np.load(p,allow_pickle=False) as z:
            spectra.append(z["spectrum"])
            moments.append(z["moments"])
            one.append(z["first"])
        rows.append(r)
        print(c.name,"verified reference",i,flush=True)
    keys=("sha","start","last","tail","overlap")
    ranges={str(r["trajectory"]):{k:r[k] for k in keys} for r in rows}
    (out/"observations.json").write_text(json.dumps(ranges,indent=2,sort_keys=True)+"\n")
    return (np.stack(spectra,axis=1),np.stack(moments,axis=1),np.stack(one)),rows


def local_reference(root,c,tracks,full):
    a,records=references(root/"reference50"/"rk",c,tracks)
    obs=[]
    alive=np.array([bool(records[str(i)]["verified"]) for i in c.ids()])
    for t in range(c.horizon+1):
        sp,st,_=summarize_native(a[t],alive,full)
        obs.append((sp,st))
    rows=[dict(trajectory=i,sha=array_id(a[:,i]) if alive[i] else None,
              **records[str(i)]) for i in c.ids()]
    return (np.stack([v[0] for v in obs]),np.stack([v[1] for v in obs]),a[1].copy()),rows


def pack(root,c,out,cache,header,records,times,jobs):
    if not (out/"complete.json").is_file():
        raise ValueError("forecast must be sealed first")
    w,ids,sha=launch_fields(root,c)
    if sha!=header["source"] or ids!=header["ids"] or header["input"]!=array_id(w):
        raise ValueError("different forecast inputs")
    full=FullGrid(c.n,c.cells)
    if c.src=="case1":
        obs,rows=local_reference(root,c,records,full)
    elif c.split=="validate":
        obs,rows=additional(root,c,cache,out,full)
    else:
        source,_=raw_source(root/"kf",c)
        obs,rows=observed(source,c,full)
    save(out/"reference.csv",rows)
    available=np.array([bool(r.get("verified",True)) for r in rows])
    init=describe(w)
    if any(not np.allclose(initial[available],series[0,available],rtol=1.e-12,atol=1.e-14)
                  for initial,series in zip(init,obs[:2],strict=True)):
        raise ValueError("initial summaries disagree")
    compact={"available":available}
    for m in ("public",*jobs):
        if m=="public":
            sp,st,one=obs
            ok=np.ones(c.count,bool)
        else:
            sp,st,one=recovered(cache,c,jobs[m],records[m],times[m],init)
            ok=np.array([not int(r["failed_step"]) for r in records[m]])
        r=reduce_group(sp,st,one,obs[2],ok&available,c)
        compact.update({m+"_"+k:a for k,a in r.items()})
        print(c.name,m,int(ok.sum()),flush=True)
    dest=out/"statistics.npz"
    np.savez_compressed(dest,**compact)
    (out/"statistics.sha256").write_text(digest(dest)+"  statistics.npz\n")
