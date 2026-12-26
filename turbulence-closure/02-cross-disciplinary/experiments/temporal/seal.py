"""Check the prediction seal, the score tables and optional independent audit."""
from dataclasses import dataclass
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import numpy as np

HERE = Path(__file__).resolve().parent
PLAN = "bd6c7601243593c504c233343e0c45b775153c6e64ddb593c96c03f3a859e567"
H = 570*np.pi/(256*7)
TEST = "2461fa5a2ea817c0332f53c17bdb43edeb173602b81a6c5e21418e3967da6441"
EXTRA = ("deviator/reserve", "alternating/reserve")
NEW = ("halo/reserve", "cascade/next50", "li50/next50")
MORE = "1fd9879000e8c2db466667ef53398ec06d117283b1f0d6ac2d4f4e79e93786e7"
ADDENDUM = "b3209a3941db93f38972e4cf266be2ab5781d7cdec7ca71ae4eb3530f986311f"
GROUPS = ("transport/extended", "transport/whole", "reserve/reserve",
          "match/stationary", "match/reserve", "match/stationary64", "match/reserve64", *EXTRA, *NEW)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def at(rows, methods, ids):
    items = {(v["tag"], int(v["trajectory"])): v for v in rows}
    check(len(rows) == len(items) and set(items) == {(m, i) for m in methods for i in ids},
          "incomplete trajectory table")
    return {m: [items[m, i] for i in ids] for m in methods}


@dataclass(frozen=True)
class Case:
    key: str
    root: Path = HERE.parent

    def __post_init__(self):
        check(self.key in GROUPS, "unknown group")

    @property
    def name(self):
        return self.key.split("/")[1]

    @property
    def stage(self):
        return self.key.split("/")[0]

    @property
    def folder(self):
        return self.root/self.stage/"results"/self.name

    @property
    def match(self):
        return self.stage in ("match", "li50")

    @property
    def peer(self):
        if not self.match and self.name in ("reserve", "next50"):
            return Case({"reserve":"match/reserve", "next50":"li50/next50"}[self.name], self.root)
        return None

    @property
    def group(self):
        extended = self.name == "extended"
        stationary = self.name.startswith("stationary")
        first, count = (1, 39) if extended else (0, 50 if self.name == "next50" else 30)
        stop, burn = (241, 61) if extended else (200, 40) if stationary else (499, 99)
        split = "validate" if extended else "train" if self.name.startswith(("reserve","next50")) else "test"
        g = dict(name=self.name, src="kf", split=split, n=64, first=first, count=count,
                 horizon=stop, burn=burn, cells=2, origin=25 if stationary else 0)
        if self.match:
            g["bits"] = 64 if self.name.endswith("64") else 32
        return g

    @property
    def ids(self):
        g = self.group
        return list(range(g["first"], g["first"]+g["count"]))

    @property
    def output(self):
        return self.root/"temporal"/"results"/self.key

    @property
    def lock(self):
        return self.output/"scores.lock.json"


def audit_check(c, audit, files, main, registration):
    a = read(audit)
    check(a["primary"] == main, "independent primary")
    if c.stage == "transport":
        check(a["group"] == c.name and a["checked_output_tables"] is True
              and a["hashes"]["statistics"] == files["statistics.npz"], "transport audit")
        stamp = a["hashes"]
    else:
        stamp = a["provenance"]
        check(a["status"] == "ok" and a["mismatches"] == 0, "independent audit failed")
        proofs = a["checked_files" if c.match else "checked_hashes"]
        for name in ("statistics.npz", "scores.csv", "decision.csv"):
            check(proofs[name] == files[name], ("audit does not match score", name))
        if c.match:
            check(a["group"] == c.name and stamp["reference"] ==
                  (c.folder/"reference_inputs.sha256").read_text().split()[0], "match audit")
    check(stamp["lock"] == registration and stamp["seal"] == files["complete.json"],
          "different audited group")


def inspect(c, audit=None):
    """No observed series or prediction caches accessed here."""
    check(digest(HERE/"PLAN.md") == PLAN, "temporal registration changed")
    dst = c.folder
    rec = read(dst/"complete.json")["data"]
    check({"setup.csv", "times.csv", "tracks.csv", "run.json"} <= set(rec),
          "prediction not sealed")
    for k, h in rec.items():
        check(bool(re.fullmatch(r"(run\.json|setup\.csv|times\.csv|tracks\.csv|resume-\d+\.csv)", k))
              and digest(dst/k) == h, ("invalid forecast seal", k))
    required = ["complete.json", "statistics.sha256", "statistics.npz",
                "scores.csv", "decision.csv", "reference.csv"]
    if c.match:
        required += ["effective.csv", "reference_inputs.sha256"]
    if c.name == "extended":
        required += ["observations.json"]
    files = {**rec, **{k: digest(dst/k) for k in required}}
    check((dst/"statistics.sha256").read_text().split() == [files["statistics.npz"], "statistics.npz"],
          "statistics not locked")
    reg = c.root/c.stage/"locked"/(c.name+".json")
    cfg, header = read(reg), read(dst/"run.json")
    primary = {"transport": "strip", "reserve": "lean", "match": "micro",
               "deviator": "vector", "alternating": "color", "halo": "halo",
               "cascade": "ladder", "li50": "ladder"}[c.stage]
    check(header["config"] == cfg and cfg["group"] == c.group and cfg["primary"] == primary
          and digest(reg) in header["code"].values() and abs(header["step_duration"]-H) < 1e-14
          and [v["trajectory"] for v in header["ids"]] == c.ids, "window or registry mismatch")
    refs = table(dst/"reference.csv")
    check([int(r["trajectory"]) for r in refs] == c.ids and all(
        re.fullmatch("[a-f0-9]{64}", r["sha"]) for r in refs), "reference IDs")
    methods = [j["tag"] for j in cfg["jobs"]]
    check(len(set(methods)) == len(methods) and primary in methods and
          all(m.isascii() and m.isidentifier() and m != "public" for m in methods),
          "duplicate or invalid methods")
    raw = at(table(dst/"tracks.csv"), methods, c.ids)
    effective = at(table(dst/"effective.csv"), methods, c.ids) if c.match else raw
    scores = at(table(dst/"scores.csv"), ["public", *methods], c.ids)
    ok = {}
    for tag, records in scores.items():
        ok[tag] = np.array([v["success"] == "True" for v in records])
        for j, (v, alive) in enumerate(zip(records, ok[tag])):
            expect = tag == "public" or int(effective[tag][j]["failed_step"]) == 0
            check(v["success"] == str(expect) and (not alive or np.isfinite(float(v["log_E"]))),
                  ("censoring", tag))
            if tag != "public":
                check(all(raw[tag][j][k] == str(x) for k, x in header["ids"][j].items()),
                      ("trajectory mismatch", tag))
    decisions = table(dst/"decision.csv")
    check(len(decisions) == len(methods)-1 and {r["base"] for r in decisions}
          == set(methods)-{primary}, "decision roster")
    for row in decisions:
        left, right = ok[primary], ok[row["base"]]
        check(row["tag"] == primary and int(row["common"]) == (left & right).sum()
              and int(row["candidate_failed"]) == (~left).sum()
              and int(row["base_failed"]) == (~right).sum(), "decision counts")
    proof = None
    if audit is not None:
        audit_check(c, audit, files, primary, digest(reg))
        proof = {"file": os.path.relpath(audit.resolve(), c.root), "sha256": digest(audit)}
    receipt = dict(group=c.key, registration=digest(reg), plan=PLAN, files=files, audit=proof)
    if c.key in EXTRA:
        check(digest(HERE/"ADDENDUM.md") == ADDENDUM, "supplement change")
        receipt["supplement"] = ADDENDUM
    if c.key in NEW:
        check(digest(HERE/"MORE.md") == MORE, "extension changed")
        receipt["supplement"] = MORE
    if c.peer is not None:
        peer = c.peer
        other = locked(peer)
        check(all(header[k] == other["header"][k] for k in ("source", "input", "ids"))
              and [v["sha"] for v in refs] == [v["sha"] for v in other["refs"]],
              "reserve inputs or reference differ")
        receipt["match_lock"] = digest(peer.lock)
    return dict(receipt=receipt, tags=["public", *methods], primary=primary, ok=ok,
                header=header, refs=refs, tracks=raw, effective=effective, scores=scores)


def seal(c, audit=None):
    if audit is None:
        for folder in (c.folder, c.folder.parent, c.root/c.stage/"independent"):
            candidate = folder/(c.name+"-audit.json")
            if candidate.is_file():
                audit = candidate
                break
    stamp = inspect(c, audit)["receipt"]
    c.output.mkdir(exist_ok=True, parents=True)
    if c.lock.exists():
        check(stamp == read(c.lock), "score lock already exists and differs")
    else:
        with c.lock.open("x") as f:
            json.dump(stamp, f, sort_keys=True, indent=2)
            f.write("\n")
    return stamp


def locked(c):
    receipt = read(c.lock)
    audit = receipt["audit"]
    ledger = inspect(c, c.root/audit["file"] if audit else None)
    check(ledger["receipt"] == receipt, "score material changed since seal")
    return ledger
