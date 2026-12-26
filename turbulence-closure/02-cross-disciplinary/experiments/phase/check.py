"""Read the compact CSVs, enforce all one-step guarantees and summarize refusals."""
import argparse
import csv
from collections import defaultdict
from mpmath import mp
from run import OUT, WIDTHS


def read(file, root=OUT):
    with (root / f"{file}.csv").open() as f:
        return [{k: (v if not v or k in ("case", "method") else mp.mpf(v))
                 for k, v in row.items()} for row in csv.DictReader(f)]


def group(data, *by):
    results = defaultdict(list)
    for row in data:
        results[tuple(row[k] for k in by)].append(row)
    return results


def total(data, k):
    return sum(int(row[k]) for row in data)


def fmt(a):
    return mp.nstr(a, 9)


def slope(rows, col):
    by = {int(r["n"]): r[col] for r in rows}
    return mp.log10(abs(by[17]/by[18]))


def maximums(rows, cols):
    for col in cols:
        print(col, fmt(max(abs(r[col]) for r in rows if r[col] != "")))


def check(root=OUT):
    d, s, p, r, v, res = [read(k, root) for k in
                           ("derivatives", "spectrum", "phase", "radius", "predictor", "resolution")]
    assert list(map(len, (d, s, p, r, v, res))) == [32, 1536, 768, 16, 32, 512]
    print("Derivative discrepancies")
    gapcols = [k for k in d[0] if "gap" in k]
    maximums(d, gapcols)
    assert max(abs(row[k]) for row in d for k in gapcols if row[k] != "") < mp.mpf("1e-70")
    assert all(x["true_slack"] > 0 and x["strict_gap"] < mp.mpf("1e-65") for x in s)
    for table, checks in [(s, [("trigger", "gain", "certificate"),
                               ("trigger", "strict_gain", "strict_cert")]),
                          (p, [("trigger", "gain", "certificate"),
                               ("center_trigger", "center_gain", "center_cert")])]:
        for row in table:
            for action, gain, cert in checks:
                if row[action]:
                    assert row[gain] > 0 and row[cert] > 0
                    assert row[gain] >= row[cert] * (1-mp.mpf("1e-20"))
                else:
                    assert row[gain] == row[cert] == 0
    assert all(x["margin"] > 0 and x["reachable"] and x["energy_drift"] < mp.mpf("1e-65")
               for x in p)
    for table in [r, v]:
        ratio = [k for k in table[0] if k.endswith("ratio")]
        maximums(table, ratio)
        assert all(0 <= row[k] < 1 for row in table for k in ratio)
    print("Spectrum: case, mean, bound, actions / all, n<=5 actions, still outside, any shell worse")
    for (case, avg, kind), rows in group(s, "case", "mean", "method").items():
        print(case, int(avg), kind, total(rows, "trigger"), len(rows),
              total([x for x in rows if x["n"] <= 5], "trigger"),
              sum(x["after_gap"] > mp.mpf("1e-65") for x in rows),
              sum(x["worsened_shells"] > 0 for x in rows))
    print("Phase: target, moves / all, n<=5 moves, centers, centers n<=5, first successful n")
    for (kind,), rows in group(p, "method").items():
        first = [min(int(x["n"]) for x in rows if x["trigger"] and x["inv_s"] == inv
                     and x["ngm"] == m) for inv in WIDTHS for m in (4, 6)]
        short = [x for x in rows if x["n"] <= 5]
        print(kind, total(rows, "trigger"), len(rows), total(short, "trigger"),
              total(rows, "center_trigger"), total(short, "center_trigger"), first)
        for key in ("raw", "after", "spectrum_error"):
            vals = [slope(xs, key) for xs in group(rows, "inv_s", "ngm").values()]
            print("  slope", key, fmt(min(vals)), fmt(max(vals)))
    pred = {(row["case"], row["inv_s"], row["ngm"]): row for row in d}
    for table in (s, [x for x in p if x["method"] == "R45"]):
        errors = []
        for x in table:
            if x["n"] != 18:
                continue
            theory = pred[x["case"], x["inv_s"], x["ngm"]]
            if "mean" in x:
                observed = x["signed_gap"] / x["h"] * (1+x["mean"])
                expected = theory["S9_expected" if x["method"] == "S9" else "S7_expected"]
            else:
                observed = x["signed_raw"] / x["h"]
                expected = theory["P3_expected"]
            errors.append(abs(observed-expected)/abs(expected))
        print("Worst relative endpoint quotient error", fmt(max(errors)))
        assert max(errors) < mp.mpf("1e-7")
    maximums(res, [k for k in res[0] if k not in ("case", "inv_s", "ngm", "n", "h")])
    maximums(p, ("energy_drift", "miss"))
    print("All reported inequalities passed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=type(OUT), default=OUT)
    mp.dps = 55
    check(p.parse_args().out)
