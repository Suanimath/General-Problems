"""Temporal complement. Modes seal, run and cached-summary replay."""
from argparse import ArgumentParser
import csv
import io
import json
from pathlib import Path
import tempfile
import numpy as np

from seal import Case, GROUPS, PLAN, HERE, check, digest, locked, read, seal, table
from observations import reference, recovered, verify
from series import FIELDS, LAGS, LOSSES, DRAWS, SEED, features, errors, noise, rows


def summary(c, ledger, work, cache, match_cache):
    group = c.group
    names = ledger["tags"]
    ok = np.stack([ledger["ok"][tag] for tag in names])
    shape = (*ok.shape, len(FIELDS))
    grids = {"full": 1, **({"even": 2} if c.match else {})}
    data = {"ok": ok, "tags": np.array(names), "ids": np.array(c.ids),
            "primary": np.array(ledger["primary"]), "grids": np.array(list(grids)),
            "fields": np.array(FIELDS), "losses": np.array(LOSSES), "lags": np.array(LAGS)}
    for grid in grids:
        for key, leading in (("loss", (4,)), ("V", (4,)), ("sd", ()), ("drift", ())):
            data[grid+"_"+key] = np.full(shape[:-1]+leading+(4,), np.nan)
    clocks = table(c.folder/"times.csv")
    check({v["tag"] for v in clocks} == set(names[1:]), "time roster")
    target = {}
    s, q, sources = reference(c, ledger, work, cache, match_cache)
    initial = s[0], q[0]
    with np.load(c.folder/"statistics.npz", allow_pickle=False) as official:
        for i, tag in enumerate(names):
            if i:
                blocks = [v for v in clocks if v["tag"] == tag]
                s, q = recovered(c, ledger, blocks, cache, tag, initial)
            a = verify(c, ledger, official, tag, s, q)
            for grid, step in grids.items():
                x = features(a[:, group["burn"]+group["burn"]%step::step], step)
                if i == 0:
                    target[grid] = x
                    data[grid+"_noise"] = noise(x)
                y = {k: v[ok[i]] for k, v in target[grid].items()}
                data[grid+"_loss"][i, ok[i]] = errors(x, y)
                for key in ("V", "sd", "drift"):
                    data[grid+"_"+key][i, ok[i]] = x[key]
    return data, sources


def make_tables(data):
    names = list(map(str, data["tags"]))
    primary = str(data["primary"])
    check(tuple(data["losses"]) == LOSSES and tuple(data["fields"]) == FIELDS
          and tuple(data["lags"]) == LAGS, "different analysis specification")
    output = {"means.csv": [], "pairs.csv": [], "noise.csv": []}
    for grid in data["grids"]:
        a = {k: data[grid+"_"+k] for k in ("loss", "V", "sd", "drift", "noise")}
        for dest, items in zip(output.values(), rows(grid, names, primary, a, data["ok"]),
                               strict=True):
            dest.extend(items)
    encoded = {}
    for name, items in output.items():
        buf = io.StringIO()
        fields = dict.fromkeys(k for r in items for k in r)
        writer = csv.DictWriter(buf, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)
        encoded[name] = buf.getvalue()
    return encoded


def run(c, work, cache, match_cache=None):
    ledger = locked(c)
    dest = c.output/"summary"
    check(not dest.exists(), "summary already exists")
    data, sources = summary(c, ledger, work, cache, match_cache)
    tables = make_tables(data)
    check(locked(c)["receipt"] == ledger["receipt"], "score change during read")
    with tempfile.TemporaryDirectory(dir=c.output) as directory:
        tmp = Path(directory)
        np.savez_compressed(tmp/"tracks.npz", **data)
        for name, text in tables.items():
            (tmp/name).write_text(text)
        provenance = dict(group=c.key, lock=digest(c.lock), plan=PLAN, source=sources,
            input=ledger["header"]["input"], seed=SEED, draws=DRAWS,
            implementation={p.name: digest(p) for p in sorted(HERE.glob("*.py"))},
            files={k: digest(tmp/k) for k in ("tracks.npz", *tables)})
        (tmp/"integrity.json").write_text(json.dumps(provenance, indent=2, sort_keys=True)+"\n")
        tmp.rename(dest)
    return provenance


def replay(c):
    """Recompute all table cells from the small per-track archive, no upstream data."""
    folder = c.output/"summary"
    report = read(folder/"integrity.json")
    check(report["lock"] == digest(c.lock) and report["plan"] == PLAN == digest(HERE/"PLAN.md")
          and report["group"] == c.key and report["draws"] == DRAWS and report["seed"] == SEED,
          "different analysis or score lock")
    for f in ("tracks.npz", "means.csv", "pairs.csv", "noise.csv"):
        check(digest(folder/f) == report["files"][f], ("changed summary", f))
    with np.load(folder/"tracks.npz", allow_pickle=False) as data:
        computed = make_tables(data)
    for name, text in computed.items():
        old, new = table(folder/name), list(csv.DictReader(io.StringIO(text)))
        check(len(old) == len(new), "row count")
        for row, expected in zip(old, new):
            check(row.keys() == expected.keys(), "table schema")
            for k, v in row.items():
                if expected[k] != v:
                    check(np.isclose(float(expected[k]), float(v), rtol=2e-12, atol=2e-14),
                          ("replay mismatch", name, k))


def main():
    p = ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    for action in ("seal", "run", "replay"):
        q = commands.add_parser(action)
        q.add_argument("key", choices=GROUPS)
        if action == "seal":
            q.add_argument("--audit", type=Path)
        if action == "run":
            q.add_argument("--work", type=Path, required=True)
            q.add_argument("--cache", type=Path, required=True)
            q.add_argument("--match-cache", type=Path)
    a = p.parse_args()
    c = Case(a.key)
    if a.command == "seal":
        receipt = seal(c, a.audit)
        print("sealed", digest(c.lock), "independent audit", receipt["audit"] is not None)
    else:
        if a.command == "run":
            run(c, a.work, a.cache, a.match_cache)
        replay(c)
        print("replayed", c.key, c.output/"summary")


if __name__ == "__main__":
    main()
