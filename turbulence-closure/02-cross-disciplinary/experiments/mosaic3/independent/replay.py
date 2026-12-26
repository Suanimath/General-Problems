"""Replay the official JAX error and the independent double-precision projection."""
from functools import lru_cache
from bridge import HERE, previous, reuse
from contract import BASES, GRIDS, METHODS, nominal, read, require, stages
from registry import SHAPES, mask, fourier_full

second = previous("replay")
field = second.field
custom = {m: v for m, v in METHODS.items() if m != "fourier"}


@lru_cache(None)
def retained(m, n):
    if m in SHAPES:
        return mask(m, n, *field.frequencies(n)[:2])
    return second.retained(m, n)


def check_budget():
    proof = read(HERE/"synthetic_budget.json")
    require(proof["synthetic"] and proof["jax"] == "0.10.0", "synthetic trace")
    for n in GRIDS:
        row = proof["traces"][str(n)]
        upstream, tests = row["upstream"], row["custom"]
        require(set(upstream) == set(BASES) and set(tests) == set(custom), "incomplete FFT trace")
        s, f = 25*n//4, 4
        plan = row["fourier"]
        require(plan["steps"] == s and plan["every"] == s//f and
                plan["force_sha256"] == upstream["exponax"]["force_sha256"] and
                plan["per_step"] == dict(IRFFT=8, RFFT=2) and
                plan["outside_steps"] == dict(FFT=6, IFFT=9, RFFT=1, IRFFT=4) and
                plan["core"] == nominal("fourier", n)[2] == 10*s and
                plan["weighted_with_io"] == nominal("fourier", n)[3] == fourier_full(n),
                ("Fourier cost", n))
        for m, trace in tests.items():
            rhs, size, core, full = nominal(m, n)
            require(trace["cumulative_rhs"] == [stages(m, j*s//f) for j in range(1, f+1)] and
                    trace["cumulative_rhs"][-1] == rhs and
                    (trace["quadrature"], trace["core"], trace["with_io"]) == (size, core, full),
                    ("inconsistent host trace", m, n))
            if m in SHAPES:
                require(trace["alias_margin"] > 0 and trace["paired_relative"] < 5.e-13 and
                        trace["active_nonzero"]+1 == retained(m, n).sum(), ("support", m, n))
    return proof


diagnose = reuse(second.support_diagnostic, METHODS=custom, retained=retained)
reload = reuse(second.reload, support_diagnostic=diagnose, check_budget=check_budget)
