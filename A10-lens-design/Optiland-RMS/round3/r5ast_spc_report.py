"""External Cartesian profiling of CPU-budgeted terminal designs. No optimization."""

import time, sys
from collections import defaultdict
import numpy as np
from r5ast_spc5 import qc, read, write
from r5ast_trials import Module, prescription
from r5ast_support import mechanics
from r5ast_exact import assess


def independent(tag):
    x, I, d = qc.baseline(tag)
    B = Module()
    B.cfg = d
    p = prescription(B, x, False, d["slot"])
    t0 = time.process_time()
    wall = time.monotonic()
    low = assess(p, 16, 64)
    high = assess(p, 32, 128)
    geo = mechanics(p)
    extra = geo["n_rays_per_field_color"] * len(geo["fields"]) * 3
    n = extra + 30 * (16 * 64 + 1 + 32 * 128 + 1)
    accepted = (
        geo["min_sep"] >= 0
        and geo["max_cap"] < 1.0
        and geo["max_dist"] < 0.02
        and geo["track"] <= 80
        and geo["BFD"] >= 10
        and geo["min_t"] >= 0.0
        and geo["cos2"] > 0
    )
    return dict(
        low=low,
        high=high,
        geom=geo,
        independent_proxy_ok=bool(accepted),
        cpu_s=time.process_time() - t0,
        wall_s=time.monotonic() - wall,
        rays=n,
        ids=qc.desc(I),
    )


def summary(src, tag):
    dataset = read(src)
    groups = defaultdict(list)
    starts = {}
    for run in dataset["plan"]:
        name = run["tag"]
        D = read(name)
        t = D["clock"]["counters"]
        if D["key"] not in starts:
            starts[D["key"]] = independent(D["key"])
        ref = starts[D["key"]]
        _, orig, doc = qc.baseline(D["key"])
        identity = (doc["slot"], qc.exact_identifier(orig))
        passed = [x for x in D["attempts"] if x.get("measure", {}).get("proxy_ok")]
        valid = [t["measure"]["score"] for t in passed]
        q = D["summary"]
        ids = [(u["slot"], qc.exact_identifier(u["ids"])) for u in passed]
        distinct_scores = [v for k, v in zip(ids, valid) if k != identity]
        for r in D["roots"]:
            assert r["root"]["simple"]
        assert len(valid) == q["passed"]
        row = dict(
            name=name,
            key=D["key"],
            kind=D["kind"],
            score_start=D["start"]["score"],
            cpu_s=D["clock"]["cpu_s"],
            wall_s=D["clock"]["wall_s"],
            budget=D["clock"]["cap_s"],
            rays=t["primary"] + t["extremum"],
            completed=t["completed"],
            grad=t["grad"],
            rejected=t["rejected"],
            surfaces=t["surfaces"],
            traces=t["calls"],
            eligible=q["passed"],
            started=q["started"],
            returned=q["scores"],
            roots=q["roots"],
            coverage=q["candidates"],
            stop=D["stop"],
            reasons=D["failures"],
            distinct_tuples=len(set(ids)),
            ordered_changes=len(distinct_scores),
            best_changed=min(distinct_scores) if distinct_scores else None,
            crossings=q["crossings"],
            aiming_passes=t["aiming_passes"],
            reverse_channels=t["reverse_channels"],
            adjoint_rays=t["adjoint_rays"],
        )
        if valid:
            y = independent(name)
            delta = abs(y["low"]["score"] - min(valid))
            row.update(
                best=min(valid),
                median=float(np.median(valid)),
                audit=y,
                diff=delta,
                improvement=min(valid) - D["start"]["score"],
                split=y["high"]["blue_red_um"][-1],
                split_move=y["high"]["blue_red_um"][-1] - ref["high"]["blue_red_um"][-1],
                high_score_change=y["high"]["score"] - ref["high"]["score"],
            )
            print(
                name, q["passed"], q["started"], row["best"], delta, row["audit"]["independent_proxy_ok"]
            )
        else:
            print(name, "no eligible endpoint", D["stop"])
        groups[D["kind"]].append(row)
    summary = {}
    for kind, rows in groups.items():
        stats = {
            k: sum(r[k] for r in rows)
            for k in (
                "cpu_s",
                "wall_s",
                "budget",
                "rays",
                "completed",
                "grad",
                "rejected",
                "surfaces",
                "traces",
                "eligible",
                "started",
                "returned",
                "roots",
                "coverage",
                "crossings",
                "ordered_changes",
                "aiming_passes",
                "reverse_channels",
                "adjoint_rays",
            )
        }
        vals = [r["best"] for r in rows if "best" in r]
        stats.update(
            n=len(rows),
            seeds_with_return=len(vals),
            seeds_improved=sum(r.get("improvement", np.inf) < -1e-12 for r in rows),
            best=min(vals) if vals else None,
            median=float(np.median(vals)) if vals else None,
            independent_pass=sum(r.get("audit", {}).get("independent_proxy_ok", False) for r in rows),
        )
        stats.update(
            eligible_per_start=stats["eligible"] / stats["started"] if stats["started"] else None,
            changed_per_eligible=stats["ordered_changes"] / stats["eligible"]
            if stats["eligible"]
            else None,
        )
        summary[kind] = stats
        print(kind, stats)
    write(tag, dict(src=src, summary=summary, groups=groups, anchors=starts))


if __name__ == "__main__":
    summary(*sys.argv[1:])
