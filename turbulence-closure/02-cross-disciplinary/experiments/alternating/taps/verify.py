"""Read-only replay of certificates, designs, matrix examples and synthetic tests."""
import argparse
from pathlib import Path
import json

import certify
import witness
import weak

HERE=Path(__file__).resolve().parent


def snapshot(filename):
    return json.loads((HERE/filename).read_text())


def main(exact_only=False,pilot=False):
    if not __debug__:
        raise RuntimeError("Assertions required")
    assert certify.check()==snapshot("certificates.json")
    assert witness.check()==snapshot("witnesses.json")
    assert weak.check()==snapshot("weak.json")
    print("OK  exact order, stability, history bounds and growing examples",flush=True)
    if exact_only:
        return
    import design
    import replay
    import synthetic
    if pilot:
        from pilot import check
        flags=check()
        print("Floating pilot recovered each local centre",
              {k:v["recovered"] for k,v in flags.items()},flush=True)
    selected=design.check()
    original=snapshot("selection.json")
    for key,row in selected.items():
        for field in ("A","B","samples","representable"):
            assert row[field]==original[key][field]
    print("OK  discrete search and dyadic coefficients",flush=True)
    cases=replay.check()
    saved=snapshot("replay.json")
    for key,value in cases.items():
        for new,old in zip(value["branch"],saved[key]["branch"],strict=True):
            assert max(abs(new[k]-old[k]) for k in old)<2.e-11
    print("OK  direct scalar roots and two-step companion matrices",flush=True)
    sim=synthetic.check()
    gold=snapshot("synthetic.json")
    for part in ("ode","fourier"):
        assert list(sim[part]["steps"])==gold[part]["steps"]
        for name in cases:
            for mode,row in sim[part][name].items():
                if mode=="roundoff":
                    continue
                target=gold[part][name][mode]["error"]
                for a,b in zip(row["error"],target,strict=True):
                    assert abs(a-b)<max(4.e-12,2.e-5*b),(part,name,mode,a,b)
    print("OK  manufactured nonlinear ODE, Fourier advection and FP32 checks")


if __name__=="__main__":
    args=argparse.ArgumentParser()
    group=args.add_mutually_exclusive_group()
    group.add_argument("--exact-only",action="store_true",help="requires only Python 3.10+")
    group.add_argument("--pilot",action="store_true",help="include the exploratory SLSQP stage")
    main(**vars(args.parse_args()))
