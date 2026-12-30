"""Inspect, never pool or relabel, separately recorded equal-CPU runs."""

import sys
from pathlib import Path
from r5ast_spc5 import read, write, qc
from r5ast_spc_report import summary


def panel(tag, *sources):
    assert tag.startswith("r5ast_spc") and tag.replace("_", "").isalnum()
    configs = set()
    plans = []
    seeds = {}
    arms = set()
    setup = 0.0
    for name in sources:
        src = read(name)
        setup += src["common_setup_s"]
        for row in src["plan"]:
            raw = read(row["tag"])
            rkey = (raw["key"], raw["kind"], raw["seed"])
            assert rkey not in arms, ("duplicate arm", rkey)
            arms.add(rkey)
            assert raw["summary"] == row["summary"] and raw["clock"] == row["clock"]
            assert "stop" in raw and raw["clock"]["cpu_s"] > 0
            assert raw["files"]["anchor"] == qc.sha("models/" + raw["key"] + ".json")
            assert raw["files"]["catalogue"] == qc.sha("glass.json") and raw["files"][
                "extra"
            ] == qc.sha("runs/q4_catalog.json")
            configs.add(
                (raw["cpu"], tuple(raw["pin"]), raw["precision"], raw["seed"], raw["clock"]["cap_s"])
            )
            a = (raw["files"]["anchor"], raw["start"]["score"])
            if raw["key"] in seeds:
                assert seeds[raw["key"]] == a
            seeds[raw["key"]] = a
            if raw["best"] is not None:
                assert Path("models/" + row["tag"] + ".json").is_file()
            plans.append(row)
    assert len(configs) == 1
    coverage = {key: sorted(k for j, k, _ in arms if j == key) for key in seeds}
    assert len(set(map(tuple, coverage.values()))) == 1, "Incomplete block. Do not mix unpaired seeds."
    report = dict(
        sources=sources,
        common_setup_s=setup,
        plan=plans,
        coverage=coverage,
        context=next(iter(configs)),
    )
    write(tag, report)
    summary(tag, tag + "Report")


if __name__ == "__main__":
    panel(*sys.argv[1:])
