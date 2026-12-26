"""Local synthetic checks. No solver, test data or predictions are accessed."""
from unittest.mock import patch
from pathlib import Path

import numpy as np

from fields_cpu import Grid
from sealed import SEALED, load_manifests, require


def fail_closed():
    # A bad digest in any sealed item must fail before CSV parsing.
    import json
    from hashlib import sha256
    metadata = {name:b"placeholder" for name in SEALED}
    hashes = {name:sha256(data).hexdigest() for name,data in metadata.items()}
    path = Path("synthetic")
    def read(p):
        return metadata[p.name]
    metadata["predictions.json"] = json.dumps(hashes).encode()
    with patch.object(Path,"read_bytes",read):
        for item in SEALED:
            original = metadata[item]
            metadata[item] += b"x"
            try:
                load_manifests(path)
            except ValueError as err:
                require(str(err)==f"SHA-256 mismatch for {item}","wrong failure")
            else:
                raise AssertionError(item)
            metadata[item] = original


def exact_field():
    for n in (32,64):
        # A non-axis-aligned wave with |k|=5 probes the orientation and
        # Gaussian transfer. DC and both boundary modes must be removed.
        grid = Grid(n)
        w = np.zeros((1,2,64,64),complex)
        w[:,:,32,32] = 4.
        w[:,:,32-n//2,32] = 10.
        w[:,:,32,32-n//2] = 20.
        w[:,:,35,36] = -.5j
        w[:,:,29,28] = .5j
        target = grid.reference(w)
        y,x = np.mgrid[:n,:n]*2*np.pi/n
        physical = np.sin(3*x+4*y)*np.exp(-25*(4*np.pi/n)**2/24)
        pred = np.fft.rfft2(physical,norm="forward")[None,None]*np.array([1.,1.3])[None,:,None,None]
        series,window,*_ = grid.score(pred,target)
        for key,value in dict(vorticity=.3,velocity=.3,correlation=1.,
                              spectrum_E=.69,spectrum_Z=.69).items():
            require(abs(series[key][0,1]-value)<1.e-14,key)
        for key,v in window.items():
            require(abs(v[0]-.345)<1.e-14,key)


if __name__=="__main__":
    fail_closed()
    exact_field()
    print("passed four manifest mutations and two synthetic single-wave checks")
