"""Aim for a 1 micrometre nominal focal-length margin with identical entrance pupil."""
from finish import load, refine, measure, save
from verify import export
from audit import audit
import csv
from pathlib import Path


def run():
    z, i, s = load("plane")
    records = []
    for margin in [1.e-6, 1.e-4, 5.e-4, 1.e-3, .00125, .002, .005, .01, .05, .1, .25, .5, 1.0]:
        f = 101. - margin
        eps = 1.e-6
        for grid in [3, 4]:
            z = refine(z, i, s, grid, eps, nit=36, fixed_f=f)
        r, v, a = measure(z, i, s, 5, eps)
        assert v < 1.e-9 and a[8] == 6.25 and abs(a[9] - f) < 1.e-10
        M = (r / 20.)**2
        records.append(dict(margin_mm=margin, EFL_mm=f, EPD_mm=2.*a[8],
                            native_score=M, rms_um=r, axial_FC_mm=abs(a[10]),
                            total_track_mm=sum(a[4:8])))
        print("margin mm", margin, "native score", M)
        if margin == .001:
            save("margin", z, i, s, k=5, eps=eps)
            export("margin")
            audit("margin")
    with Path("runs/efl_margin.csv").open("w") as stream:
        w = csv.DictWriter(stream, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    run()
