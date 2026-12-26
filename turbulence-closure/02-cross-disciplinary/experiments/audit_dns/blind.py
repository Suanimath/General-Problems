"""Run the frozen audit code on all four holdout files with slabwise HDF5 reads."""
import argparse
from contextlib import ExitStack
import hashlib
from pathlib import Path
from tempfile import TemporaryFile

import h5py
import numpy as np

from audit import gradient_models, labelled, pearson, score
from measure import ROOT, SIZES, aggregate, write
from preselected import ll, models


OUTPUT = ROOT/"data"/"holdout"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def holdout_frames(path, n):
    """Extract [x,y,time] to the same [y,x] order as measure.frames with one pass over chunks."""
    with ExitStack() as stack:
        files = [stack.enter_context(TemporaryFile()) for _ in range(20)]
        with h5py.File(path, "r", rdcc_nbytes=2**21) as f:
            ds = f["Omega"]
            if ds.shape != (n, n, 20) or ds.dtype != np.dtype("<f8"):
                raise ValueError((ds.shape, ds.dtype))
            for lo in range(0, n, 128):
                data = ds[:,lo:lo+128,:]
                for idx, file in enumerate(files):
                    np.ascontiguousarray(data[:,:,idx].T).tofile(file)
                del data
        for idx, file in enumerate(files):
            file.seek(0)
            omega = np.fromfile(file, dtype="<f8", count=n*n).reshape(n,n)
            if not np.isfinite(omega).all():
                raise ValueError(f"nonfinite frame {idx}")
            yield idx, omega
            del omega


def extras(P, Z, P0, Z0, Pll):
    """Additional diagnostics only; this function has no bearing on any model."""
    p = P-Pll
    y = P0-Pll
    rms = lambda x: np.sqrt(np.mean(x*x))
    return dict(resid_cc=pearson(p, y), resid_rel=rms(p-y)/rms(y),
                mean_abs_P=np.mean(np.abs(P)), mae_P=np.mean(np.abs(P-P0)),
                mean_abs_Z=np.mean(np.abs(Z)), mae_Z=np.mean(np.abs(Z-Z0)),
                sign_P=np.mean(np.sign(P)==np.sign(P0)),
                sign_Z=np.mean(np.sign(Z)==np.sign(Z0)))


def analyze(grid, truth, info):
    # Extend the locked main comparison with already-specified variants only.
    estimates = dict(models(grid, info))
    estimates["patch10"] = ll(grid, True, 5/4, True)
    ngm = dict(gradient_models(grid, top=6))
    estimates.update({k: ngm[k] for k in ("NGM8","NGM10","NGM12")})
    P0, Z0, _ = grid.powers(truth)
    Pll = grid.powers(estimates["LL"])[0]
    for row in score(grid, truth, additional=lambda _: estimates.items()):
        name = row["model"]
        stress = truth if name == "FDNS" else (ngm[name] if name in ngm else estimates[name])
        P, Z, _ = grid.powers(stress)
        assert (row["P"], row["Z"]) == (P.mean(), Z.mean())
        row.update(extras(P, Z, P0, Z0, Pll))
        if name == "NGM2":
            row["sign_P"] = np.nan
        yield row


def run(folder, out):
    all_scores, inputs = [], []
    for case in (1,2,3,4):
        name = f"Case{case}-test"
        path = folder/f"{name}.mat"
        n = 2048 if case == 4 else 1024
        inputs.append(dict(case=case, filename=path.name, sha256=digest(path),
                           dns_n=n, coarse_n=SIZES[case], count=20))
        rows, diagnostics = [], []
        for idx, omega in holdout_frames(path, n):
            info = dict(case=case, split="test", frame=idx, n=SIZES[case])
            checksum = hashlib.sha256(omega).hexdigest()
            grid, truth = labelled(omega, SIZES[case])
            for row in analyze(grid, truth, info):
                rows.append(dict(case=case, split="test", frame=idx,
                                 frame_sha256=checksum, **row))
            del grid, truth, omega
            diagnostics.append(info)
            if (idx+1)%5 == 0:
                print(f"{name} {idx+1}/20", flush=True)
        assert len(rows)==20*15 and len(diagnostics)==20
        all_scores.extend(rows)
        write(out/f"{name}.csv", rows)
        write(out/f"{name}-coefficients.csv", diagnostics)
        write(out/f"{name}-summary.csv", list(aggregate(rows)))
    write(out/"input_files.csv", inputs)
    write(out/"by_case.csv", list(aggregate(all_scores)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, help="unpacked files Case1-test.mat through Case4-test.mat")
    p.add_argument("--out", type=Path, default=OUTPUT)
    args = p.parse_args()
    run(args.folder, args.out)
