"""Aggregate auditable diagnostics. No proxy model is promoted to a competition score."""

import numpy as np
from r5ast_spc5 import read, write


def aggregate(name):
    rows = read("r5ast_spc" + name)["trials"]
    strict = [x for x in rows if x.get("anchor", {}).get("strict", False)]
    roots = [r for t in strict for x in t["scan"] for r in x["roots"]]
    tests = [r["verify"] for r in roots if "verify" in r]
    checks = [
        r for r in tests if r["det"] < 0.0 and r["eig"][0] < 0.0 < r["eig"][1] and min(r["oldeig"]) > 0.0
    ]
    return dict(
        strict=len(strict),
        tested=len(rows),
        contacts=[x["anchor"]["ac"] for x in strict],
        simple_roots=sum(r["simple"] for r in roots),
        roots=len(roots),
        roots_with_Hessian=len(tests),
        checked_MI1=len(checks),
        max_stationarity=max(r["grad"] for r in tests),
        max_relative_antisymmetry=max(r["relanti"] for r in tests),
        max_tangent=max(r["tangent_error"] for r in tests),
        negative_interval=[min(r["eig"][0] for r in tests), max(r["eig"][0] for r in tests)],
        min_positive=min(r["eig"][1] for r in tests),
        least_abs_det=min(abs(r["det"]) for r in tests),
    )


def main():
    out = {s: aggregate(s) for s in ("5B", "7A")}
    out["identity_max_reprojection"] = np.max(np.asarray(read("r5ast_spc7A")["checks"])[:, 1:], axis=0)
    gauge = read("r5ast_spc_verify")
    out["gauge"] = dict(
        bends=len(gauge),
        max_per_ray=max(r["diff"] for r in gauge),
        max_abs_defect=max(abs(r["objective_error"]) for r in gauge),
    )
    for kind in ("7phase", "5phase", "7astig"):
        source = read("r5ast_spc" + kind)
        rows = [r for group in source["tests"] for r in group]
        out[kind] = dict(
            cuts=len(rows),
            cases=sum(r["steps"] for r in rows),
            error_columns=np.max([r["err"] for r in rows], axis=0),
            cpu=source["clock"]["cpu_s"],
        )
    spec = read("r5ast_spc7spectrum")
    rows = spec["rows"]
    for kind in ("kkt", "astig", "both"):
        subset = [r for r in rows if kind == "both" or r["label"] == kind]
        fast = sum(r["fast"] for r in subset)
        direct = sum(r["direct"] for r in subset)
        out["spectrum_" + kind] = dict(
            cuts=len(subset),
            finite=sum(r["finite"] for r in subset),
            signs=sum(r["different_signs"] for r in subset),
            max_abs=max(r["abs"] for r in subset),
            max_norm=max(r["rel"] for r in subset),
            fast=fast,
            direct=direct,
            speed_ratio=direct / fast,
        )
    print(out)
    write("r5ast_spcMetrics", out)


if __name__ == "__main__":
    main()
