"""Reconstruct one KF256 validation interval without any learned closure.

Uses scipy.fft with normalized 2-D DFTs and ordinary NumPy arrays. Equations and
the five-stage CN/RK4 coefficients are from JAX-CFD commit 0ec4a4c3c000b853485fcdf7f13de05f6f53b788.
Source pointers and the independent validation checks are in README.md.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import fft

from fetch_first import CHUNK, FRAME, N_FRAMES

HERE = Path(__file__).resolve().parent
N = 256
DT = (2*np.pi / N)*0.5/7
STRIDE = 570
X = fft.fftfreq(N, d=1/N)[:, None]
Y = fft.rfftfreq(N, d=1/N)[None, :]
Q = X*X + Y*Y
INV = np.divide(1, Q, out=np.zeros_like(Q), where=Q!=0)
MASK = (X >= -85) & (X < 85) & (Y <= 85)
DERIV = np.stack([1j*Y*INV, -1j*X*INV, 1j*X+0*Q, 1j*Y+0*Q])
A = (0, .1496590219993, .3704009573644, .6222557631345, .9582821306748, 1)
B = (0, -.4178904745, -1.192151694643, -1.697784692471, -1.514183444257)
C = (.1496590219993, .3792103129999, .8229550293869, .6994504559488, .1530572479681)


def frame(root, t):
    """Access only the downloaded first validation trajectory, in [x,y] order."""
    if not 0 <= t < N_FRAMES:
        raise ValueError(t)
    fname = root / f"frames-{t - t%CHUNK:03d}.raw"
    return np.fromfile(fname, offset=(t%CHUNK)*FRAME, count=N*N,
                       dtype="<f4").reshape(N, N).astype(np.float64)


def encode(w):
    return fft.rfft2(w, norm="forward", workers=1)


def decode(a):
    return fft.irfft2(a, norm="forward", workers=1)


def rel(w, target):
    return np.linalg.norm(w-target)/np.linalg.norm(target)


def nonlinear(a):
    u, v, wx, wy = decode(DERIV*a)
    return encode(-u*wx-v*wy)


class Integrator:
    """Crank–Nicolson for the linear terms, low-storage RK for advection and forcing."""
    def __init__(self, dt=DT, mask=MASK, viscosity=.001, drag=.1):
        rho = viscosity*Q+drag
        self.op = []
        for i in range(5):
            r = .5*dt*(A[i+1]-A[i])*rho
            self.op.append((B[i], (1-r)/(1+r), C[i]*dt/(1+r)))
        self.mask = mask

    def step(self, a):
        h = 0.
        for beta, lin, fac in self.op:
            h = nonlinear(a)*self.mask + beta*h
            h[0, 4] -= 2   # The rfft coefficient of -4 cos(4y) is -2.
            a = lin*a + fac*h
        return a


def save(name, rows):
    with (HERE/name).open("w", newline="") as f:
        out = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def audit_pair(root, t, mask=MASK, scan=False):
    # No coefficient from the target enters the trajectory or numerical scheme.
    initial, target = frame(root,t), frame(root,t+1)
    z = encode(initial)
    solver = Integrator(mask=mask)
    row = dict(frame=t, mask="jax" if mask is MASK else "symmetric",
               persistence=rel(initial,target))
    if mask is MASK:
        one = Integrator(dt=.00175).step(z)
        twenty = z
        short = Integrator(dt=.02/12)
        for _ in range(12):
            twenty = short.step(twenty)
        row.update(rel_zenodo=rel(decode(one),target), rel_paper_10s=rel(decode(twenty),target))
    else:
        row.update(rel_zenodo="", rel_paper_10s="")
    history = []
    before = None
    for i in range(1, STRIDE+2):
        z = solver.step(z)
        if i in (1,11,12,500,STRIDE-1,STRIDE,STRIDE+1) or scan:
            pred = decode(z)
            err = rel(pred,target)
            history.append(dict(frame=t, steps=i, elapsed=i*DT, rel_l2=err))
            if i in (1,11,12,500,STRIDE-1,STRIDE,STRIDE+1):
                row[f"rel_{i}"] = err
            if i == STRIDE-1:
                before = pred
            if i == STRIDE:
                center = pred
            if i == STRIDE+1:
                slope = (pred-before)/(2*DT)
                shift = np.vdot(target-center, slope)/np.vdot(slope,slope)
                row["fitted_elapsed"] = STRIDE*DT + shift
                row["correlation"] = np.corrcoef(center.ravel(),target.ravel())[0,1]
    row["best_checked_step"] = min(history, key=lambda r:r["rel_l2"])["steps"]
    if scan:
        save("stride_scan.csv", history)
    return row


def audit(root):
    rows = []
    for t in (32,0,200,498):
        row = audit_pair(root,t,scan=t==32)
        rows.append(row)
        save("rollout.csv", rows)
        print(row, flush=True)
    # Changing only the mask tests the significance of the real-FFT edge convention.
    rows.append(audit_pair(root,32,mask=(abs(X)<=85) & (Y<=85)))
    print(rows[-1],flush=True)
    save("rollout.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scratch", type=Path)
    audit(p.parse_args().scratch)
