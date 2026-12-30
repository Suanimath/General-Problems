"""A single guarded CPU stream with resumable blocks.
All operations are local analyses; no export or submission.
"""

import sys, time, traceback, importlib
from pathlib import Path


def run(mode="checks"):
    tasks = {
        "checks": [
            ("module", "check", "module"),
            ("screen", "test", "screen"),
            ("rational", "run", "id"),
            ("lines", "run", "lines"),
            ("chart", "verify", "chart"),
            ("chroma", "verify", "chroma"),
            ("chroma", "dualverify", "dual"),
            ("inc", "check", "inc"),
        ],
        "fold": [("fold", "verify", "fold")],
        "trade": [("trade", "run", "trade")],
        "bridge": [("bridge", "run", "bridge"), ("bridge", "refine", "bridge_end")],
        "cross": [("cross", "proof", "fractions"), ("cross", "sweep", "cross")],
        "zero": [("interval", "run", "zero"), ("compare", "run", "compare")],
        "front": [
            ("front", "stage", "front"),
            ("trials", "experiment", "front_full"),
            ("trials", "polish", "front_end"),
        ],
        "snell": [("snell", "run", "snell")],
        "stats": [("stats", "run", "stats")],
        "higher": [("interval", "run", "highbound")],
        "positive": [("positive", "run", "positive")],
        "free": [("free", "check", "free_test"), ("free", "run", "free")],
        "flux": [("balance", "run", "balance2"), ("flux", "check", "flux")],
        "walk": [("continue", "scan", "walk")],
        "balance": [("balance", "run", "balance")],
        "support": [("support", "run", "support")],
        "air": [
            ("trials", "screen", "rank"),
            ("trials", "panel", "panel"),
            ("trials", "experiment", "full"),
            ("trials", "polish", "end"),
        ],
        "critical": [
            ("inc", "run", "incArcs"),
            ("super", "pool", "super"),
            ("super", "search", "follow"),
        ],
        "inverse": [
            ("chroma", "bands", "all"),
            ("chroma", "retrace", "retrace"),
            ("trials", "experiment", "conj"),
            ("trials", "polish", "conj_end"),
        ],
    }
    kw = {
        "front_full": dict(src="r5ast_front", tag="r5ast_front_full"),
        "front_end": dict(src="r5ast_front_full", tag="r5ast_front_end"),
        "highbound": dict(tag="r5ast_highbound", goal="0.001", depth="11"),
        "balance2": dict(tag="r5ast_balance2"),
        "all": dict(cap="260"),
        "conj": dict(src="r5ast_retrace", tag="r5ast_conj"),
        "conj_end": dict(src="r5ast_conj", tag="r5ast_conj_end"),
    }
    first = time.monotonic()
    fail = []
    for f in mode.split(","):
        for file, method, tag in tasks[f]:
            if Path("runs/r5ast_" + tag + ".json").exists():
                print("resume", tag, flush=True)
                continue
            print("begin", tag, time.monotonic() - first, flush=True)
            try:
                getattr(importlib.import_module("r5ast_" + file), method)(**kw.get(tag, {}))
            except Exception as exc:
                fail.append((file, method, str(exc)))
                traceback.print_exc()
                if f != "checks":
                    break
            print("end", tag, time.monotonic() - first, flush=True)
    if fail:
        raise RuntimeError(fail)


if __name__ == "__main__":
    run(*sys.argv[1:])
