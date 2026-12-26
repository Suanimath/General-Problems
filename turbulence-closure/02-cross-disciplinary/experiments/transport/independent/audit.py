"""Read only compact, sealed transport outputs. No simulation or field access."""
from argparse import ArgumentParser
import json
import math
from pathlib import Path

import numpy as np

from audit_ledger import check, GROUPS, rows, sealed, ledger
from audit_stats import contrasts, METRICS, score, summary


def agreement(value, text, key):
    if value is None:
        valid = text == ""
    elif isinstance(value, (bool, str)):
        valid = str(value) == text
    elif isinstance(value, int):
        valid = int(text) == value
    else:
        valid = math.isclose(float(text), float(value), rel_tol=5.e-11, abs_tol=2.e-12)
    check(valid, (key, value, text))


def index(path, columns):
    data = rows(path)
    lookup = {tuple(v[k] for k in columns): v for v in data}
    check(len(lookup) == len(data), ("duplicates", path.name))
    return lookup


def compare(folder, case, main, result, scores):
    """Only entered after independent reduction. No published values feed decisions."""
    cost = index(folder/"cost.csv", ["tag"])
    front = index(folder/"frontier.csv", ["tag"])
    main_table = index(folder/"decision.csv", ["tag", "base"])
    scored = index(folder/"scores.csv", ["tag", "trajectory"])
    high = case.src == "case1"
    means = index(folder/"means.csv", ["tag", "cohort"] if high else ["tag"])
    if high:
        blocks = index(folder/"pairs.csv", ["tag", "base", "metric", "cohort"])
    fields = ("wall_s", "device_s", "fft_units", "job_s", "setup_s", "full_charge",
              "transfer_s", "transfer_device_s", "steps")
    check(set(cost) == set(front) == {(tag,) for tag in scores}, "published roster")
    for tag, values in result["methods"].items():
        for field in fields:
            agreement(values[field], cost[tag,][field], ("cost", tag, field))
        for field in ("frontier", "best_within", "scored", "successful"):
            agreement(values[field], front[tag,][field], ("frontier", tag, field))
        mean = means[tag, "all"] if high else means[tag,]
        if not high:
            for field in ("projects", "projected", "min_factor", "first_failure"):
                agreement(values[field], mean[field], ("monitor", tag, field))
            agreement(values["failed"], mean["failures"], ("failure count", tag))
        else:
            agreement(values["scored"], mean["paired_successes"], ("scored", tag))
        for field in METRICS:
            agreement(values[field], mean[field], ("mean", tag, field))
        for pos, i in enumerate(case.ids):
            row = scored[tag, str(i)]
            ok = bool(np.isfinite(scores[tag]["log_E"][pos]))
            agreement(ok, row["success"], ("availability", tag, i))
            for field in (METRICS if high else scores[tag]):
                value = scores[tag][field][pos] if ok else None
                agreement(value, row[field], ("score", tag, i, field))
    check(set(main_table) == {(main, b) for b in result["primary_vs"]}, "published contrasts")
    for b, decision in result["primary_vs"].items():
        record = main_table[main, b]
        for field, v in decision.items():
            if field == "added":
                pair = blocks.get((main, b, "log_E", "added"))
                check(bool(pair) == bool(v["common"]), "added cohort")
                if pair:
                    for key, column in (("common", "common"), ("gained", "gain"),
                                        ("low95", "low"), ("high95", "high")):
                        agreement(v[key], pair[column], ("added", b, key))
            else:
                agreement(v, record[field], ("decision", b, field))


def audit(folder, lock, case, compare_tables=False):
    config, jobs, ids, hashes = sealed(folder, lock, case)
    cost, failed = ledger(folder, case, jobs, ids)
    scores, available = score(folder/"statistics.npz", case, failed)
    if (folder/"reference.csv").is_file():
        refs = rows(folder/"reference.csv")
        check([int(r["trajectory"]) for r in refs] == case.ids, "reference ids")
        if case.src == "case1":
            check([r["verified"] for r in refs] == list(map(str, available)), "reference holes")
    primary = config["primary"]
    pairs = contrasts(case, primary, scores, failed, cost, available)
    decision = (all(pairs[b]["meets_joint"] for b in ("ngm6", "jh"))
                if case.name == "extended" else None)
    result = dict(group=case.name, hashes=hashes, primary=primary,
                  missing_reference=np.array(case.ids)[~available].tolist(),
                  both_registered_pass=decision,
                  methods=summary(case, scores, failed, cost, available), primary_vs=pairs)
    if compare_tables:
        compare(folder, case, primary, result, scores)
    result["checked_output_tables"] = compare_tables
    return result


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path, help="root containing each named group")
    p.add_argument("--groups", nargs="+", required=True, choices=list(GROUPS))
    p.add_argument("--locks", type=Path, default=Path(__file__).resolve().parents[1]/"locked")
    p.add_argument("--out", type=Path, help="optional directory for the independent JSON files")
    p.add_argument("--compare", action="store_true", help="also check the published score tables")
    args = p.parse_args()
    for name in args.groups:
        result = audit(args.results/name, args.locks/(name+".json"), GROUPS[name], args.compare)
        content = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n"
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            target = args.out/(name+"-audit.json")
            tmp = target.with_suffix(".tmp")
            tmp.write_text(content)
            tmp.replace(target)
        else:
            print(content, end="")
            continue
        print(name, result["primary"], "both_registered_pass", result["both_registered_pass"],
              "tables_checked", args.compare)
        for b in ("ngm6", "jh", "band"):
            v = result["primary_vs"][b]
            print(" ", b, "common", v["common"], "failures", v["candidate_failed"],
                  v["base_failed"], "log_E gain", v["gained"], "within", v["within"])


if __name__ == "__main__":
    main()

