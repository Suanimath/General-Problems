"""Refine and score representatives of the endpoint study under the original rules."""
from base import names, measure, save
from finish import solve
from verify import export
import numpy as np


def produce():
    with np.load("models/tangent.npz") as src:
        Z, I, S, C = (src[key] for key in ("z", "i", "s", "c"))
    eps = 1.e-5
    for mode in (6, 11, 15, 16):
        tested = 0
        for j in np.argsort(C):
            if S[j] != mode:
                continue
            tested += 1
            if tested > 5:
                print("No feasible candidate for mode", mode)
                break
            z = solve(Z[j], I[j], mode, eps)
            size, violation, state = measure(z, I[j], mode, 5, eps)
            print("mode", mode, "proxy", C[j], "native", size, "violation", violation)
            if violation > 1.e-8 or state[9] < 99. or size > 4.0:
                continue
            tag = "alt" + str(mode)
            save(tag, z, I[j], mode, k=5, eps=eps)
            export(tag)
            break
    export("tanref_1")
    export("tanref_2")


if __name__ == "__main__":
    produce()
