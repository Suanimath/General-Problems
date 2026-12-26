"""Compare the two FP64 input table constructors on the production grid family."""
from hashlib import sha256
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
import json

import numpy as np


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def report(root):
    files={"mixed":root/"factor.py","stress":root/"bounds"/"stress.py"}
    out={"sources":{name:digest(f) for name,f in files.items()},"coefficients":{}}
    for name,path in files.items():
        spec=spec_from_file_location(name,path)
        module=module_from_spec(spec)
        spec.loader.exec_module(module)
        for n in (32,64,128):
            for m in (3*n//2,25*n//16):
                for d in (0,2,3):
                    t=module.features(n,m,d,cells=2.,half=True)
                    if t.dtype!=np.complex128:
                        raise ValueError((name,n,m,d,t.dtype))
                    out["coefficients"][f"{name}/{n}/{m}/{d}"]=sha256(t.tobytes()).hexdigest()
    return out


if __name__=="__main__":
    import sys
    base=Path(__file__).resolve().parents[1]
    current=report(base)
    if len(sys.argv)>1:
        other=report(Path(sys.argv[1]))
        if current["coefficients"]!=other["coefficients"]:
            raise ArithmeticError("changed GPU input table")
        current["previous_sources"]=other["sources"]
    else:
        ref=json.loads((base/"peer"/"tables.json").read_text())
        if current!={k:v for k,v in ref.items() if k!="previous_sources"}:
            raise ValueError("GPU input table checksums or sources differ")
    print(json.dumps(current,sort_keys=True,indent=2))
