"""Streaming HDF5 evaluation. Select a split explicitly and keep train and test separate."""
import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

from audit import labelled, score

ROOT = Path(__file__).resolve().parent
SIZES = {1: 128, 2: 128, 3: 512, 4: 512}


def frames(file, count):
    with h5py.File(file, "r", rdcc_nbytes=2**21) as f:
        if "slnWorDNS" in f:
            yield 0, f["slnWorDNS"][:]
            return
        ds = f["Omega"]
        if ds.ndim != 3:
            raise ValueError(ds.shape)
        if ds.shape[0] == ds.shape[1]:
            axis = 2
        elif ds.shape[1] == ds.shape[2]:
            axis = 0
        else:
            raise ValueError(ds.shape)
        nt = ds.shape[axis]
        stop = count or nt
        if not 1 <= stop <= nt:
            raise ValueError((count, nt))
        batch_size = max(1, 192*2**20//(8*ds.shape[1]**2))
        for lo in range(0, stop, batch_size):
            hi = min(stop, lo+batch_size)
            data = ds[:, :, lo:hi] if axis == 2 else ds[lo:hi]
            for i in range(hi-lo):
                # MATLAB documents [Time,Y,X]. HDF5 dimensions in v7.3 reverse the order.
                frame = data[:, :, i].T if axis == 2 else data[i]
                yield i+lo, np.ascontiguousarray(frame, dtype=np.float64)
            del data


def aggregate(all_rows):
    models = defaultdict(list)
    for row in all_rows:
        models[(row["case"], row["split"], row["model"])].append(row)
    for (case, split, model), rows in models.items():
        def values(key):
            return np.array([float(row[key]) for row in rows])
        result = dict(case=case, split=split, model=model, count=len(rows))
        for key in ["cc_P", "cc_Z", "cc_tau12", "rel_P", "rel_Z"]:
            result[key] = np.mean(values(key))
        for key in ["P", "Z", "Zcurl"]:
            result["avg_"+key] = np.mean(values(key))
            result["avg_ref_"+key] = np.mean(values(key+"_ref"))
            result["ratio_"+key] = np.sum(values(key))/np.sum(values(key+"_ref"))
            result["mean_ratio_"+key] = np.mean(values("ratio_"+key))
        yield result


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(path, case, split, count, out, additional=None):
    rows = []
    for i, omega in frames(path, count):
        target = SIZES[case]
        checksum = hashlib.sha256(np.ascontiguousarray(omega, dtype='<f8')).hexdigest()
        inputs, truth = labelled(omega, target)
        for item in score(inputs, truth, additional):
            rows.append(dict(case=case if split != "K1" else "K1", split=split,
                             frame=i, frame_sha256=checksum, **item))
        del inputs, truth
    name = f"Case{case}-{split}" if split != "K1" else split
    summary = list(aggregate(rows))
    write(out/f"{name}.csv", rows)
    write(out/f"{name}-summary.csv", summary)
    for x in summary:
        print(name, x["model"], x["count"], " ".join(
            f"{k}={x[k]:.10g}" for k in ["cc_P", "ratio_P", "mean_ratio_P", "ratio_Z",
                                         "ratio_Zcurl", "rel_P"]), flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path, help="DNS directory or K1 sample file")
    cli.add_argument("split", choices=["K1", "train", "test"])
    cli.add_argument("--cases", nargs="+", type=int, choices=list(SIZES), default=[1])
    cli.add_argument("--count", type=int, help="First snapshots per case, omit for all")
    cli.add_argument("--out", type=Path, default=ROOT/"data")
    cli.add_argument('--trial', action='store_true', help='Include preliminary band model and LL')
    args = cli.parse_args()
    additional = None
    if args.trial:
        from candidate import trial_models
        additional = trial_models
    if args.split == "K1":
        evaluate(args.folder, 1, "K1", 1, args.out, additional)
    else:
        for case in args.cases:
            path = args.folder / f"Case{case}-{args.split}.mat"
            evaluate(path, case, args.split, args.count, args.out, additional)


if __name__ == "__main__":
    main()
