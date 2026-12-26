"""Read-only cross-check using completed CPU archives and the frozen LES code."""
import numpy as np

from holdout import OUT, TMP, WORK, array_hash, load, prediction, sha
from solver import Grid, LES

FIELD_TOL = 1e-10
SCORE_TOL = 1e-11
BUDGET_TOL = 1e-9


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


class Archive:
    def __init__(self, frame, info, initial):
        self.root = OUT/f"frame_{frame:02d}"
        marker = load(self.root/"complete.json")
        for filename, digest in marker["files"].items():
            require(sha(self.root/filename) == digest, f"CPU artifact changed: {filename}")
        inp = load(self.root/"input.json")
        require(inp["info"]["raw_sha256"] == info["raw_sha256"] and
                inp["id"] == marker["id"] and inp["w0_id"] == array_hash(initial),
                "mismatched CPU and GPU initial conditions")
        self.dns = np.load(TMP/(marker["id"]+".npy"), allow_pickle=False)
        require(marker["reference_id"] == array_hash(self.dns), "bad CPU DNS cache")
        self.frame, self.initial = frame, initial
        self.rows = {}

    def __call__(self, label, gpu, values):
        oracle = load(self.root/f"{label}.json")
        rows = gpu["trace"]
        require(gpu["status"] == oracle["status"] == "complete", f"{label}: incomplete")
        require(gpu["attempted"] == gpu["executed"] == oracle["attempted"] and
                gpu["dt"] == oracle["dt"], f"{label}: step count or step size changed")
        require(len(rows) == len(oracle["trace"]) == len(values) == 6 and
                all(x["step"] == y["step"] and x["t"] == y["t"]
                    for x, y in zip(rows, oracle["trace"])), f"{label}: sample mismatch")
        if label == "dns":
            cpu = self.dns
        else:
            cpu_meta, cpu = prediction(self.initial, gpu["method"], gpu["steps"])
            require(cpu_meta["status"] == "complete" and len(cpu) == 6, "CPU replay failed")
        g = Grid(LES)
        err = max(np.sqrt(g.dot(v-w, v-w) / g.dot(w, w)) for v, w in zip(values, cpu))
        shell = max(abs(x["shell"][k]-y["shell"][k]) for x, y in zip(rows, oracle["trace"])
                    for k in y["shell"])
        score = max([abs(gpu[k]-oracle[k]) for k in ("mean_E", "mean_Z") if k in oracle]
                    + [abs(x["error"][k]-y["error"][k]) for x, y in zip(rows, oracle["trace"])
                       for k in y.get("error", {})] + [0.])
        defect = max(abs(x["budget"][k]) for x in rows[1:] for k in ("E_defect", "Z_defect"))
        if gpu["method"] == "band":
            require(all(gpu[k] == oracle[k] for k in ("checked", "triggers", "capped"))
                    and gpu["excess"] <= SCORE_TOL, f"{label}: limiter mismatch")
        result = dict(max_relative_field=err, max_abs_shell=shell, max_abs_score=score,
                      max_abs_budget_defect=defect, gpu_s=gpu["gpu_s"],
                      cpu_archive_wall_s=oracle["wall_s"], steps=gpu["steps"])
        print(f"{label} max relative field {err:.3g}, max absolute score {score:.3g}", flush=True)
        require(err < FIELD_TOL and shell < SCORE_TOL and score < SCORE_TOL
                and defect < BUDGET_TOL, f"{label}: disagreement {result}")
        self.rows[label] = result

    def finish(self):
        expected = {"dns"} | {m+"_main" for m in WORK} | {m+"_work" for m in WORK if m != "ngm6"}
        require(self.rows.keys() == expected, "incomplete method matrix")
        return dict(frame=self.frame, status="passed", samples=6, field_tol=FIELD_TOL,
                    score_tol=SCORE_TOL, budget_tol=BUDGET_TOL, runs=self.rows)
