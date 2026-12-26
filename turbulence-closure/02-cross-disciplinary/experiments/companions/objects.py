"""Numeric readers for the public 64-grid LC and EPD models. No unpickler."""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen
import hashlib
import json
import pickletools
import struct
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from learned.checkpoint import DT,H,manifest

ROOT="https://storage.googleapis.com/gresearch/jax-cfd/public_models/"
PREFIX="modular_step_model/~/"
LAYERS={"lc":7,"epd":15}
BINDINGS={
    "lc":"2a3ed3fc36553e60d8883f0b3ca7974eeb1f93b88df8c05d2211e7369159567c",
    "epd":"40ae4db7b4969a45fb43eab5fcd99e0542f8d167980ff433b272a9c7738a2002"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def suffix(i):
    return f"_{i}" if i else ""


def layer(key,i):
    if key=="lc":
        scope,index="forward_pass/forward_cnn_tower",i
    elif i==0:
        scope,index="step_fn/encode/forward_cnn_tower",0
    elif i<13:
        block,index=divmod(i-1,3)
        scope="step_fn/process/residual_block_tower/forward_cnn_tower"+suffix(block)
    else:
        scope,index="step_fn/decode/forward_cnn_tower",i-13
    return PREFIX+scope+"/periodic_conv_2d"+suffix(index)+"/~/conv2_d"


def filters(key,i):
    d=5 if key=="epd" and i==13 else 3
    return (d,d,64 if i else 2,2 if i==LAYERS[key]-1 else 64)


def conv_macs(key):
    return sum(int(np.prod(filters(key,i))) for i in range(LAYERS[key]))*64**2


@dataclass(frozen=True)
class Pinned:
    key:str
    generation:str
    length:int
    digest:str
    pairs:tuple
    dt_pos:int
    config_pos:int

    @property
    def name(self):
        return self.key.upper()+"_ckpt.pkl"

    def read(self,raw):
        if PINS.get(self.key)!=self or type(raw) is not bytes or (
              len(raw)!=self.length or sha(raw)!=self.digest):
            raise ValueError("unrecognized object")
        # Disassemble inert opcodes from this exact file only. Do not follow GLOBAL,
        # BUILD, REDUCE, memo references, or execute the strings in the object.
        ops=[(j,op.name,arg) for op,arg,j in pickletools.genops(raw)]
        by={j:(k,v) for j,k,v in ops}
        names=[layer(self.key,i) for i in range(LAYERS[self.key])]
        expected=[p for pair in self.pairs for p in pair]+[self.dt_pos]
        labels=[v for j,k,v in ops if k=="BINUNICODE" and len(v)<55]
        if (ops[0]!=(0,"PROTO",3) or ops[-1]!=(self.length-1,"STOP",None)
            or [j for j,k,v in ops if k.endswith("BINBYTES") and len(v)>1]!=expected
            or [v for j,k,v in ops if k=="BINUNICODE" and v.startswith(PREFIX)]!=names
            or labels!=["eval_params","b","f4","<","w","model_time_step","f8",
                       "model_config_str","step"] or by[self.length-8]!=("BININT",500000)
            or by[self.dt_pos]!=("SHORT_BINBYTES",struct.pack("<d",DT))):
            raise ValueError("unrecognized fields")
        opcode,config=by[self.config_pos]
        if opcode!="BINUNICODE" or sha(config.encode())!=BINDINGS[self.key]:
            raise ValueError("unexpected layout")
        arrays={}
        for i,(name,(ib,iw)) in enumerate(zip(names,self.pairs,strict=True)):
            shape=filters(self.key,i)
            out={}
            for tag,idx,s in (("b",ib,(shape[-1],)),("w",iw,shape)):
                a=np.frombuffer(by[idx][1],dtype="<f4").reshape(s)
                if a.flags.writeable or not np.isfinite(a).all():
                    raise ValueError("invalid tensor")
                out[tag]=a
            arrays[name]=out
        return arrays

    def load(self,directory):
        with (Path(directory)/self.name).open("rb") as f:
            return self.read(f.read(self.length+1))

    @property
    def url(self):
        return ROOT+self.name+"?generation="+self.generation

    def fetch(self,directory):
        directory.mkdir(exist_ok=True,parents=True)
        path=directory/self.name
        if not path.exists():
            with urlopen(self.url,timeout=45) as response:
                raw=response.read(self.length+1)
            self.read(raw)
            with path.open("xb") as f:
                f.write(raw)
        return self.load(directory)


PINS={
 "lc":Pinned("lc","1635548258133164",751291,
     "e303d3b72a5cca659299b2e5f4c27c899f64db777a81ecc573276697afd98836",
     ((343,653),(5402,5706),(153303,153607),(301204,301508),(449105,449409),
      (597006,597310),(744907,744960)),749680,749719),
 "epd":Pinned("epd","1635548258120952",2197724,
     "f230fba01f83fad88232e4df226f2b79d01f85ce0166698d9d0d97e790212d09",
     ((345,655),(5426,5730),(153351,153655),(301276,301580),(449201,449505),
      (597128,597432),(745055,745359),(892980,893284),(1040907,1041211),
      (1188834,1189138),(1336759,1337063),(1484686,1484990),(1632613,1632917),
      (1780514,1780818),(2190561,2190614)),2195367,2195415)}


def summary(key,params):
    p=PINS[key]
    return dict(url=p.url,size=p.length,sha256=p.digest,step=DT,training_step=500000,
                params=manifest(params),mac=conv_macs(key),layers=LAYERS[key])


def checked(folder,key):
    params=PINS[key].load(folder)
    registry=json.loads((HERE/"manifest.json").read_text())
    if registry[key]!=summary(key,params):
        raise ValueError("metadata has changed")
    return params


if __name__=="__main__":
    opt=ArgumentParser(description=__doc__)
    opt.add_argument("directory",type=Path)
    opt.add_argument("--fetch",action="store_true")
    opt.add_argument("--write",action="store_true")
    args=opt.parse_args()
    index={}
    for key,p in PINS.items():
        params=p.fetch(args.directory) if args.fetch else p.load(args.directory)
        index[key]=summary(key,params)
        print(key,p.digest,conv_macs(key))
    if args.write:
        with (HERE/"manifest.json").open("x") as f:
            json.dump(index,f,indent=2)
            f.write("\n")
    for key in PINS:
        checked(args.directory,key)
