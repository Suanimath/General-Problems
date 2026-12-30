"""Budgeted SPC with identical single-core double-precision optics and physical score.
Virtual seven-lens and null charts are never eligible to enter the final table.
All candidate generation, scans, retries and physical six-element recovery consume
the arm's process-time budget. Independent verification remains a separate audit.
"""

from pathlib import Path
from collections import Counter
import numpy as np, sys, time, json, platform, os
from r5ast_spc5 import host, qc, write, insert, Five, shrink, Clock, Cut
from r5ast_spc_cpu import library
from r5ast_spc_kkt import Bad, anchor, scan
from r5ast_spc_select import direct_root, reduction, barrier, sweep
from r5ast_spc_grow import launch, real, measure, refine
from r5ast_spc_exchange import candidate_targets, finish
from r5ast_spc_lift import six, six_x
from r5ast_spc_astig import bundle


def canonical(index):
    k = qc.catalogue[np.all(qc.G[qc.catalogue] == qc.G[index], axis=1)]
    if len(k) != 1:
        raise Bad("missing anchor glass")
    return int(k[0])


def setup(key, kind, clock, D):
    q = six(key)
    target = None
    if kind.endswith("5"):
        rank = np.argsort(abs(q.z[:12:2] - q.z[1:12:2]))
        for j in rank:
            if j == q.face // 2:
                continue
            clock.check()
            t = clock.used()
            trial, hist = shrink(key, j, 1.0, clock)
            trace = dict(removed=int(j), stages=len(hist), seconds=clock.used() - t)
            D["setup"].append(trace)
            if trial is None:
                continue
            try:
                a = anchor(trial, clock)
            except (Bad, np.linalg.LinAlgError, RuntimeError) as exc:
                trace["issue"] = str(exc)
                continue
            trace["strict"] = a["strict"]
            trace["rms_um"] = a["rms_um"]
            if a["strict"]:
                target = int(j)
                break
        else:
            raise Bad("no strict five-element anchor")
    else:
        a = anchor(q, clock)
        if not a["strict"]:
            raise Bad("six-element anchor not strict")
    D["anchor"] = a
    D["start_removed"] = target
    info = barrier(a, clock) if kind.startswith(("color", "schur", "project")) else None
    D["anchor_s"] = clock.used()
    return a, info


def slots(n, t, rng, repeat):
    # Include the old gap, both air and glass, front and back. All methods get this order.
    k = np.arange(2 * n + 1)
    first = [2 * t] if t is not None else [8, 7, 2, 9, 4, 0, 10, 1, 6]
    tail = np.setdiff1d(k, first)
    rng.shuffle(tail)
    useful = list(first) + list(tail)
    if repeat:
        rng.shuffle(useful)
    for j in useful:
        loc = (
            [0.2, 2.0, 0.8, 4.0][repeat % 4] if j in (0, 2 * n) else [0.5, 0.18, 0.82, 0.36][repeat % 4]
        )
        yield int(j), loc


def target_glasses(q, k, target0, original):
    n = len(q.ids)
    chosen = []
    if target0 is not None:
        chosen.append(original.ids[target0])
    for i in (k // 2 - 1, k // 2):
        if 0 <= i < n and i != q.face // 2:
            chosen.append(q.ids[i])
    return [canonical(j) for j in chosen]


def direct(a, k, where, mat, clock):
    q = Five.load(a["q"])
    C = insert(q, k, where, mat)
    rs = scan(C, a, clock, step=0.8, span=13.6)
    selected = []
    for r in rs["roots"]:
        if not r["simple"]:
            continue
        f = host(C.slot, a["level"], len(C.x))
        unit = 0.0065 / (qc.G[C.I[k // 2], 1] - 1) / f.S[-3]
        r.update(slope_norm=r["slope"], unit=unit)
        selected.append((C, r, dict(k=k, where=where, mat=int(C.I[k // 2]), z=r["b"] * unit)))
    return selected, dict(
        sizes=1, crossings=len(rs["roots"]), valid_bends=rs["valid"], bends=rs["valid"] + rs["invalid"]
    )


def shortlist(pool, kind, priority, round_id, rng):
    if not pool:
        return []
    if pool[0]["gap"]:
        return list(pool)

    def utility(t):
        g = np.sqrt(max(0.0001, t["min_cos2"]))
        if kind.startswith("color"):
            return abs(t["astig"]) * g
        return abs(t["slope_power"]) * g

    # Retain one candidate near the source family and one outside.
    ranked = sorted(pool, key=utility, reverse=True)
    keep = [t for t in pool if t["mat"] in priority]
    random = pool[int(rng.integers(len(pool)))]
    if keep:
        candidate = keep[round_id % len(keep)]
    else:
        candidate = random
    group = [candidate, ranked[0], random, ranked[min(len(ranked) - 1, len(ranked) // 5)]]
    head = round_id % len(group)
    group = group[head:] + group[:head]
    dedup = {}
    for t in group:
        dedup.setdefault((t["mat"], t["lo"]), t)
    return list(dedup.values())


def schedule(a, k, where, kind, clock, info, priority, rng, rid, D):
    q = Five.load(a["q"])
    if kind == "project7":
        from r5ast_spc_project import proposals

        yield from proposals(a, k, where, kind, clock, info, priority, rng, rid, D)
        return
    if not kind.startswith("paper"):
        pool, summary = sweep(a, k, where, clock, info=info)
        selected = shortlist(pool, kind, priority, rid, rng)
        D["slots"].append(dict(k=k, where=where, round=rid, **summary))
        for t in selected[:2]:
            clock.check()
            try:
                C, R = direct_root(a, t, clock)
            except Bad:
                D["failures"]["root rescore"] += 1
                continue
            if not R["simple"]:
                D["failures"]["identity or stationarity"] += 1
                continue
            yield C, R, t
    else:
        materials = priority[:1] + [int(rng.choice(qc.catalogue))]
        if k % 2:
            materials = [canonical(q.ids[k // 2])]
        if rid % 2:
            materials = materials[::-1]
        for mat in materials:
            picks, summary = direct(a, k, where, mat, clock)
            D["slots"].append(dict(k=k, where=where, round=rid, **summary))
            if picks:
                yield picks[rid % len(picks)]


def target(C, rid, t):
    if "transfer" in t:
        return t["transfer"]["outgoing"]
    candidates = candidate_targets(C)
    near = candidates[:2]
    if C.k % 2:
        return near[rid % len(near)]
    if rid % 4 == 3:
        return candidates[-1]
    return min(near, key=lambda i: np.linalg.norm(qc.h[C.I[i]] - qc.h[t["mat"]]))


def export(tag, key, x, I, slot, score):
    assert x.shape == (43,) and I.shape == (6,)
    z, g = qc.unpack(x)
    assert np.max(abs(g - qc.G[I])) < 2.0e-12
    doc = dict(
        gap=1e-9,
        reserve=1e-9,
        cement=False,
        efl=49.500000001,
        fno=4.0799999999,
        rim_scale=1.0,
        rim_extra=1e-8,
        slot=int(slot),
        ids=qc.desc(I),
        z=z.tolist(),
        grid=16,
        proxy_um=score["rms_um"],
        margin=score["slack"],
        origin=key,
    )
    f = Path("models/" + tag + ".json")
    t = f.with_suffix(".part")
    t.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    t.replace(f)


def prepare():
    t0 = time.process_time()
    library()
    library(7)
    for level in (4, 7, 13, 14, 16):
        host(11, level)
    return time.process_time() - t0


def one(tag, key, kind, budget, seed):
    host.cache_clear()
    clock = Clock(budget)
    D = dict(
        key=key,
        kind=kind,
        seed=int(seed),
        cpu=platform.processor(),
        pin=sorted(os.sched_getaffinity(0)),
        precision="float64 optics, long-double preparatory differences",
        setup=[],
        slots=[],
        roots=[],
        attempts=[],
        best=None,
        failures=Counter(),
        files=dict(
            catalogue=qc.sha("glass.json"),
            extra=qc.sha("runs/q4_catalog.json"),
            anchor=qc.sha("models/" + key + ".json"),
        ),
    )

    def snapshot():
        D["clock"] = clock.report()
        write(tag, D)

    def failed(where, exc):
        D["failures"][where + " " + str(exc)] += 1

    try:
        original = six(key)
        D["start"] = measure(six_x(original), original.face + 6, clock)
        a, info = setup(key, kind, clock, D)
        q = Five.load(a["q"])
        _, _, _, B, _, focus = bundle(insert(q, len(q.ids) * 2, 0.1, q.ids[0]), a, clock)
        D.update(split=B, focus=focus)
        snapshot()
        best = np.inf
        seen = set()
        for rid in range(512):
            chooser = np.random.default_rng(np.random.SeedSequence([seed, rid]))
            for k, where in slots(len(q.ids), D["start_removed"], chooser, rid):
                clock.check()
                priority = target_glasses(q, k, D["start_removed"], original)
                rng = np.random.default_rng(np.random.SeedSequence([seed, rid, k]))
                try:
                    for C, R, t in schedule(a, k, where, kind, clock, info, priority, rng, rid, D):
                        key0 = (
                            k,
                            where,
                            t["mat"],
                            round(R["b"], 6),
                            t.get("transfer", {}).get("outgoing"),
                        )
                        if key0 in seen:
                            D["failures"]["duplicate generated root"] += 1
                            continue
                        seen.add(key0)
                        method = "schur" if info is not None else "spc"
                        red = reduction(C, a, R, info, clock) if info is not None else None
                        row = dict(root=R, proposal=t, reduced=red)
                        if len(q.ids) == 6:
                            row["target"] = int(target(C, rid, t))
                        D["roots"].append(row)
                        order = [-1.0, 1.0]
                        if red is not None:
                            descent = -red["B"] * red["dB"]
                            if "transfer" in t:
                                descent = t["transfer"]["incoming_power"]
                            if descent * red["pair_direction"][1] > 0:
                                order.reverse()
                        for sign in order:
                            clock.check()
                            item = dict(root_index=len(D["roots"]) - 1, sign=sign, start=clock.used())
                            D["attempts"].append(item)
                            try:
                                x, item["virtual"] = launch(C, a, R, red, method, sign, clock)
                                if len(q.ids) == 6:
                                    z, I, slot, path = finish(C, x, row["target"], clock, short=True)
                                else:
                                    z, path = real(x, C, clock)
                                    I = C.I
                                    slot = C.slot
                                item.update(last=path[-1], stages=len(path), ids=I, slot=int(slot))
                                z, y = refine(z, slot, clock)
                                clock.check()
                                item.update(measure=y, x=z)
                                if y["proxy_ok"] and y["score"] < best:
                                    best = y["score"]
                                    D["best"] = dict(
                                        attempt=len(D["attempts"]) - 1,
                                        score=best,
                                        ids=qc.desc(I),
                                        at=clock.used(),
                                        delta=best - D["start"]["score"],
                                    )
                                    export(tag, key, z, I, slot, y)
                                    print(
                                        "best",
                                        key,
                                        kind,
                                        len(D["attempts"]),
                                        best,
                                        qc.desc(I),
                                        clock.used(),
                                        flush=True,
                                    )
                            except (Bad, np.linalg.LinAlgError, RuntimeError) as e:
                                item["failed"] = str(e)
                                failed("branch", e)
                            item.update(end=clock.used())
                            # Keep completed branches across host thermal or RAM interruptions.
                            # The guard always has authority to terminate the process immediately.
                            snapshot()
                except (Bad, np.linalg.LinAlgError, RuntimeError) as e:
                    failed("slot", e)
        D["stop"] = "finite schedule exhausted"
    except Cut:
        D["stop"] = "CPU budget"
        if D["attempts"] and "end" not in D["attempts"][-1]:
            D["attempts"][-1]["failed"] = "budget"
    except (Bad, np.linalg.LinAlgError, RuntimeError) as e:
        D["stop"] = str(e)
        failed("starting point", e)
    D["clock"] = clock.report()
    measured = [t["measure"]["score"] for t in D["attempts"] if t.get("measure", {}).get("proxy_ok")]
    D["summary"] = dict(
        slots=len(D["slots"]),
        roots=len(D["roots"]),
        started=len(D["attempts"]),
        scores=sum("measure" in t for t in D["attempts"]),
        passed=len(measured),
        median=float(np.median(measured)) if measured else None,
        candidates=sum(t["sizes"] for t in D["slots"]),
        crossings=sum(t["crossings"] for t in D["slots"]),
    )
    snapshot()
    print("end", tag, D["stop"], D["summary"], D["best"], D["clock"], flush=True)
    return D


def bench(tag, keys="f4n1", kinds="paper5,paper7,phase7,color7", budget="30", seed="132170"):
    setup_s = prepare()
    print("setup", setup_s)
    plan = []
    for i, key in enumerate(keys.split(",")):
        methods = kinds.split(",")
        order = np.roll(methods, i).tolist()
        for kind in order:
            dest = f"{tag}_{key}_{kind}"
            r = one(dest, key, kind, float(budget), int(seed))
            plan.append(
                dict(
                    tag=dest,
                    **{k: r[k] for k in ("key", "kind", "seed", "clock", "best", "summary", "stop")},
                )
            )
            write(tag, dict(common_setup_s=setup_s, plan=plan))


if __name__ == "__main__":
    bench(*sys.argv[1:])

