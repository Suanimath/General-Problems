"""CPU reference for raw, synchronized Fast and line Jacobians, in rfft2 units."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
_path = sys.path.copy()
try:
    sys.path.insert(0, str(HERE.parents[1]/"climate"/"cuda"))
    from line_reference import align, complete, grid, quadratic, resize
finally:
    sys.path[:] = _path

METHODS = ("ring", "line")


def canonical(w, method):
    """Return aligned W and newly generated outer z, plus the inverse phase."""
    w = np.asarray(w, dtype=np.complex128)
    n = len(w)
    if (method not in METHODS or n < 32 or n % 32 or w.shape != (n,n//2+1)
            or not np.isfinite(w).all()):
        raise ValueError("Expected finite normalized N by N/2+1 spectrum, 32 | N, ring or line")
    if w[0,0] or w[n//2].any() or w[:,-1].any():
        w = resize(w,n)
        w[0,0] = 0.
    angles, taper = align(w)
    x,y = grid(n)[:2]
    phase = np.exp(1j*(x*angles[0]+y*angles[1]))
    aligned = w*phase.conj()
    m, width = (25*n//16,17/16) if method == "ring" else (3*n//2,1+2/n)
    z,_ = complete(resize(aligned,m),n,width,1.5,1/16,1.5*taper)
    return aligned,z,phase


def raw_bracket(w, method):
    """J_vis(W+z) for a single deconvolved W[y,kx], normalized as rfft2(norm='forward').

    No filtering, covariance, budget correction, viscosity, forcing, or time step is applied.
    The ring is refreshed at this exact state. Nyquists and the DC mode are dropped.
    """
    aligned,z,phase = canonical(w,method)
    # Remove the coarse Nyquist before rotating back. On a 3K pad a 2K
    # quadratic frequency wraps onto -K, which is also outside this crop.
    return quadratic(aligned,z,len(z))*phase
