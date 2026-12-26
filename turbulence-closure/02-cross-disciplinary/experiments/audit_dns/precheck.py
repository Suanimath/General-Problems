"""Audit the first two training frames of Cases 1 and 3, without touching any other split."""
from argparse import ArgumentParser
from pathlib import Path

from measure import ROOT, evaluate, write
from preselected import models


def run(folder, out, cases, count, split):
    for case in cases:
        diagnostics = []
        def closures(grid):
            row = dict(case=case, split=split, frame=len(diagnostics), n=grid.n)
            diagnostics.append(row)
            yield from models(grid, row)
        evaluate(folder/f"Case{case}-{split}.mat", case, split, count, out, closures)
        write(out/f"Case{case}-{split}-coefficients.csv", diagnostics)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, default=ROOT/"data"/"precheck")
    args = p.parse_args()
    run(args.folder, args.out, [1, 3], 2, "train")
