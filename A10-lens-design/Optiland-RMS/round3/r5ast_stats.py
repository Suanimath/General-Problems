"""Within-pair statistics at matched post-initialization iteration caps.
Rows are deliberately selected, sometimes repeated starts. These counts
are descriptive and are not estimates on an iid glass distribution.
"""

import numpy as np, sys, json
from pathlib import Path
from r5ast_module import save, desc


def load(tag):
    return json.loads(Path("runs/r5ast_" + tag + ".json").read_bytes())


def compare(tag, ref=0, eps=1.0e-8):
    a = np.load("models/r5ast_" + tag + ".npz")
    Y = a["scores"][-1]
    common = np.isfinite(Y[:, :, 0]).all(0)
    tests = []
    for j, name in enumerate(a["arms"]):
        if j == ref:
            continue
        idx = np.flatnonzero(common)
        q = Y[ref, idx, 0] - Y[j, idx, 0]
        o = Y[ref, idx, 1] - Y[j, idx, 1]
        order = np.argsort(-q)[:3]
        tops = []
        for k in order:
            i = idx[k]
            tops.append(
                dict(
                    i=int(i),
                    glass=desc(a["I"][i]),
                    gain=float(q[k]),
                    optical=float(o[k]),
                    before=Y[ref, i].tolist(),
                    after=Y[j, i].tolist(),
                )
            )
        tests.append(
            dict(
                test=str(name),
                better=int(sum(q > eps)),
                worse=int(sum(q < -eps)),
                equal=int(sum(abs(q) <= eps)),
                median=float(np.median(q)),
                median_optical=float(np.median(o)),
                head=tops,
            )
        )
    return dict(src=tag, ref=str(a["arms"][ref]), n=int(sum(common)), eps=eps, tests=tests)


def walk():
    a = load("walk")
    t = []
    for i in range(len(a["starts"])):
        q = load("walk_root%03d" % i)
        ref = q["rows"][-1]
        assert ref["method"] == "control"
        for k, p in enumerate(q["rows"]):
            if k == len(q["rows"]) - 1 or not p.get("path"):
                continue
            for j, z in enumerate(p["path"]):
                r = ref["path"][j]
                if "free" not in z or "free" not in r:
                    continue
                m0 = r["free"]
                m1 = z["free"]
                t.append(
                    [
                        i,
                        k,
                        j,
                        r["FC"] - z["FC"],
                        z["rms_um"] - r["rms_um"],
                        m0["merit_um"] - m1["merit_um"],
                        m0["rms_um"] - m1["rms_um"],
                        m0["FC"] - m1["FC"],
                        m0["slack"],
                        m1["slack"],
                    ]
                )
    h = np.array(t)
    counts = {}
    for eps in (1.0e-8, 1.0e-6, 1.0e-4):
        counts[str(eps)] = [
            int(sum(h[:, 5] > eps)),
            int(sum(abs(h[:, 5]) <= eps)),
            int(sum(h[:, 5] < -eps)),
        ]
    best = h[np.argsort(-h[:, 5])[:8]]
    return dict(
        n=len(h),
        counts=counts,
        lead=best.tolist(),
        metrics=[
            "root",
            "route",
            "stair",
            "gain_FC",
            "extra_rms",
            "free_gain",
            "free_rms_gain",
            "free_FC_gain",
            "slack0",
            "slack1",
        ],
    )


def follow():
    a = load("follow")["rows"]
    vals = np.array(
        [
            [r["phases"][-1]["J"], r["phases"][-1]["rms"], r["release"]["J"], r["release"]["rms"]]
            for r in a
        ]
    )
    return dict(
        n=len(vals),
        critical_before=int(sum(abs(vals[:, 0]) > 1.0)),
        critical_after=int(sum(abs(vals[:, 2]) > 1.0)),
        peak_after=float(max(abs(vals[:, 2]))),
        minimum=[float(min(vals[:, 1])), float(min(vals[:, 3]))],
    )


def bridge():
    d = np.load("models/r5ast_bridge.npz")
    order = d["order"]
    v = d["v"]
    table = []
    for glue in (False, True):
        for j, name in enumerate(d["names"]):
            ok = (order[:, 5] == glue) & np.isfinite(v[:, j, 0]) & np.isfinite(v[:, 0, 0])
            loss = v[ok, 0, 0] - v[ok, j, 0]
            paired = v[ok, 0, 1] - v[ok, j, 1]
            table.append(
                dict(
                    glue=glue,
                    method=str(name),
                    count=len(loss),
                    better=int(sum(loss > 1.0e-6)),
                    worse=int(sum(loss < -1.0e-6)),
                    gain=float(np.median(loss)),
                    gain_optical=float(np.median(paired)),
                    max_gain=float(max(loss)),
                )
            )
    return table


def regress():
    from r5ast_bridge import seed
    from r5ast_fold import Split

    data = np.load("models/r5ast_bridge.npz")
    walkdata = np.load("models/r5ast_walk.npz")
    x = walkdata["x"]
    Y = data["y"]
    count = 0
    maximum = 0.0
    for idx, r in enumerate(data["order"]):
        u = x[r[0], 3, 0]
        model = Split(u, r[5])
        for j in (5, 6):
            trial, _ = seed(model, r[5], j)
            maximum = max(maximum, float(np.max(abs(trial - Y[idx, j]))))
            count += 1
    print("bridge recomputation", count, maximum, flush=True)
    return dict(count=count, max_abs_coordinate_error=maximum)


def run(tag="r5ast_stats"):
    out = dict()
    for j, src in enumerate(["full", "conj", "front_full"]):
        if not Path("runs/r5ast_" + src + ".json").exists():
            continue
        t = compare(src, 1 if j == 1 else 0)
        out[src] = t
        print(
            src,
            [(r["test"], r["better"], r["worse"], r["head"][0]["gain"]) for r in t["tests"]],
            flush=True,
        )
    out["walk"] = walk()
    if Path("runs/r5ast_bridge.json").exists():
        out["bridge"] = bridge()
        out["centered_regression"] = regress()
    out["super"] = follow()
    print("walk", out["walk"]["counts"], "super", out["super"], flush=True)
    save(tag, out)


if __name__ == "__main__":
    run(*sys.argv[1:])
