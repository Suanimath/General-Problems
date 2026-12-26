"""Hold the preliminary hidden field fixed while increasing only the product grid."""
import argparse
from pathlib import Path
import numpy as np

from audit import labelled, pearson
from candidate import Parameters, visible, hidden, expand, products
from measure import ROOT, frames, write


def check(path):
    n = 128
    _, omega = next(frames(path, 1))
    grid, truth = labelled(omega, n)
    p0, z0, _ = grid.powers(truth)
    cfg = Parameters()
    w, g = visible(grid, int(n*cfg.scale))
    high = hidden(w, n, cfg)
    rows = []
    for label, field in (("LL", w), ("trial", w+high)):
        ref, z_ref, _ = grid.powers(products(grid, expand(field, 2*n), g))
        for m in [192, 224, 256]:
            wk = field if m == len(w) else expand(field, m)
            p, z, _ = grid.powers(products(grid, wk, g))
            rows.append(dict(model=label, m=m, cc_P=pearson(p, p0),
                             ratio_P=p.mean()/p0.mean(), ratio_Z=z.mean()/z0.mean(),
                             rel_P_change=np.linalg.norm(p-ref)/np.linalg.norm(ref),
                             rel_Z_change=np.linalg.norm(z-z_ref)/np.linalg.norm(z_ref)))
    write(ROOT/"data"/"K1-alias.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("k1", type=Path)
    check(parser.parse_args().k1)
