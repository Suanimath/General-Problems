"""Synthetic 2,304-call oracle plus sealing, timing and same-reference counterexamples."""

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from verify import run, save
from contract import (BASES, Bundle, FIRST, GRIDS, HERE, Invalid, SEEDS, SOLVERS, TRIALS, base,
                      digest, metadata, read, require, verify_sources)
from replay import reload
import numpy as np


def analytic(n, seed):
    y = (np.arange(n)+.5)*2*np.pi/n
    x = y[:, None]
    a = .03*seed+.5*np.sin(2*x)*np.cos(3*y)+.2*np.sin(4*y)
    b = -.03-np.cos(2*x)*np.sin(3*y)/3
    return np.stack((a, b), axis=-1)[:, :, None, :].astype("<f4")


def guard(work):
    real = Bundle.production(work)
    excluded = tuple(str(p) for p in (real.out, real.reference.parent, real.cache, real.prior_inputs.parent,
                                     real.source.parent/"predictions"))

    def check(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.path.abspath(os.fsdecode(args[0]))
            if any(path == q or path.startswith(q+os.sep) for q in excluded):
                raise AssertionError("test attempted to access a protected archive")

    sys.addaudithook(check)


def fixture(tmp, work):
    sys.path.insert(0, str(HERE.parent))
    import spec
    import inputs
    import evaluate
    import run as runner
    runner.ensure_ledger()
    require(inputs.config is spec.config and evaluate.names is spec.names,
            "wrong inherited evaluator")
    root = work/"mosaic"
    out, cache, reference = tmp/"out", tmp/"fake", tmp/"fixture.npz"
    start = {f"initial_{s}": analytic(128, s) for s in SEEDS}
    truth = {f"truth_{s}": np.stack([analytic(64, s)]*4) for s in SEEDS}
    np.savez(reference, horizon_times=np.arange(1, 5), **start, **truth)
    bundle = Bundle(out, cache, root/"upstream", root/"vendor_tmp/exponax", reference,
                    tmp/"first.json", digest(reference))
    with patch.object(inputs, "reference_path", return_value=reference):
        inputs.prepare(bundle.source, out, cache)
    h = read(out/"inputs.json")
    spec.dump(bundle.prior_inputs, {**h, "config": base.configuration(),
                                   "code": read(FIRST/"pins.json")["local"]})
    spec.dump(out/"hardware.json", dict(
        versions={"jax": "0.10.0", "jaxlib": "0.10.0", "exponax": "0.2.0", "jax-cfd": "0.2.1",
                  "equinox": "0.13.8"},
        synthetic=True, inputs=digest(out/"inputs.json"), device="fixture-4500",
        jax_device="fixture-4500", shared=True, cuda=13000, upstream=base.UPSTREAM,
        precision="FP32 fields, complex64 spectra", transport="in-process, synchronized to host"))
    for n in GRIDS:
        files, clock, seen = {}, [], {}
        for r in TRIALS:
            for s in SEEDS:
                x = np.load(cache/f"v0-{n}-{s}.npy", allow_pickle=False)
                for j, m in enumerate(spec.order(n, r, s)):
                    f = spec.file_name(n, s, m)
                    if r == 0:
                        alpha = {"exponax": 10., "diagonal": 4.5, "etd2": 4.8, "compact": 2.,
                                 "jax-cfd": 30., "rk4": 3.9}.get(m, 4.+SOLVERS.index(m)/4)
                        delta = np.array([.35, .5, .9, 1.], np.float32)*(
                            alpha*(1+.02*(s-6))/n)
                        a = x[None]*(1+delta[:, None, None, None, None])
                        if ((m == "limit" and n == 32 and s == 6)
                            or (m == "outer" and n == 64 and s == 7)
                            or (m == "tail" and s == 5)
                            or (m == "precise" and n == 256 and s >= 6)):
                            a[2, 1, 3, 0, 0] = np.nan
                        if m == "biased" and n == 32 and s == 6:
                            a[1] *= -5
                        np.save(cache/f, a, allow_pickle=False)
                        files[f] = spec.crc(cache/f)
                        seen[f] = spec.data_id(a), bool(np.isfinite(a).all())
                    factor = {"diagonal": .7, "etd2": .45, "rk4": 1.5}.get(
                        m, 1+.02*SOLVERS.index(m))
                    plan = .005 if not r and s == 5 else 0.
                    wall = .001*n*factor*(1+.02*r+.01*s+.002*j)+plan
                    clock.append(dict(grid=n, repeat=r, seed=s, slot=j, solver=m, input=spec.data_id(x),
                                      output=seen[f][0], wall_s=wall,
                                      plan_s=None if m in BASES else plan, identical=True,
                                      finite=seen[f][1]))
        times = out/f"times-{n}.csv"
        spec.save(times, clock)
        spec.dump(out/f"seal-{n}.json", dict(times=spec.crc(times), files=files, calls=len(clock)))
    spec.dump(out/"complete.json", {k: spec.crc(out/k) for k in
              ["inputs.json", "hardware.json", *(f"seal-{n}.json" for n in GRIDS)]})
    with patch.object(evaluate, "reference_path", return_value=reference), contextlib.redirect_stdout(io.StringIO()):
        evaluate.score(bundle.source, out, cache)
    return bundle


def rejects(fn, message):
    try:
        fn()
    except Invalid as err:
        require(message in str(err), ("wrong failure", str(err), message))
    else:
        raise AssertionError(f"did not reject {message}")


def exercise(b, folder):
    report, more = run(b)
    save(report, more, dest=folder)
    saved = read(folder/"verification.json")
    require(all(digest(folder/f) == h for f, h in saved["derived_files"].items()), "summary hashes")
    require(report["calls"] == 2304 and report["frames"] == 1152 and
            sum(report["checked_csv_rows"].values()) == 1028, "dimensions")
    raw, cost, rates = more["same_grid"], more["cost_ratios"], more["rates"]
    primary = raw["diagonal", "exponax", 64]
    second = raw["diagonal", "etd2", 64]
    require(primary["simultaneous"] and primary["simultaneous_repeats"] == 7, "strict first comparison")
    require(second["median_error_lower"] and second["fft_pass"] and not second["no_slower"]
            and not second["simultaneous"], "conditions must refer to same competitor")
    require(not raw["diagonal", "rk4", 64]["median_error_lower"], "accuracy direction")
    require(cost["diagonal", "exponax"]["registered_conditions"]
            and not cost["diagonal", "etd2"]["registered_conditions"], "cost direction")
    require(not raw["etd2", "exponax", 64]["fft_pass"], "including candidate IO")
    require(rates["diagonal", 64]["t4_hit_rate"] == 1. and
            rates["outer", 64]["survived_rate"] == 2/3, "denominators")
    by = report["solvers"]
    require(by["compact"]["status"] == "coarsest" and by["jax-cfd"]["status"] == "not_reached"
            and by["tail"]["status"] == "diverged" and by["diagonal"]["status"] == "reached",
            "all threshold cases")
    require(by["limit"]["passed"] and not by["outer"]["passed"], "32 vs 64 gate")
    require(by["limit"]["grids"][32]["seeds"][1]["t4"] == 2.
            and by["biased"]["grids"][32]["seeds"][1]["t4"] < 2., "failure propagation")
    require(by["precise"]["grids"][256]["seconds_per_time"] is None, "no surviving warm seeds")
    pins = verify_sources(b)
    h, _, files, _, outputs, _ = metadata(b, pins)
    manifest = b.prior_inputs.read_bytes()
    altered = read(b.prior_inputs)
    altered["ids"]["5"]["raw"] = "0"*64
    b.prior_inputs.write_text(json.dumps(altered))
    rejects(lambda: metadata(b, pins), "inputs differ from round one")
    b.prior_inputs.write_bytes(manifest)
    with (b.cache/"biased-32-5.npy").open("ab") as stream:
        stream.write(b"bad")
    rejects(lambda: reload(b, pins, h, files, outputs), "prediction file hash")
    clock = b.out/"times-32.csv"
    lines = clock.read_text().splitlines()
    lines[1], lines[2] = lines[2], lines[1]
    clock.write_text("\n".join(lines)+"\n")
    rejects(lambda: metadata(b, pins), "corrupted times")
    seal, complete = b.out/"seal-32.json", b.out/"complete.json"
    seal.write_text(json.dumps({**read(seal), "times": digest(clock)}))
    complete.write_text(json.dumps({**read(complete), seal.name: digest(seal)}))
    rejects(lambda: metadata(b, pins), "call order")
    return dict(synthetic=True, calls=report["calls"], frames=report["frames"],
                checked_csv_rows=report["checked_csv_rows"], derived_rows=report["derived_rows"],
                double_check=report["diagnostics"]["max_difference"],
                direct_upstream=report["diagnostics"]["upstream_checks"],
                controls=["missing final metrics", "missing audit", "wrong prior IDs",
                          "altered raw output", "altered timing", "re-signed permutation"],
                synthetic_diagonal_simultaneous=dict(exponax=primary["simultaneous"],
                                                      etd2=second["simultaneous"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    work = p.parse_args().work
    guard(work)
    with TemporaryDirectory(dir=HERE) as tmp:
        f = Path(tmp)
        empty = Bundle(f, f, f, f, f, f)
        with patch.object(np, "load", side_effect=AssertionError("raw access before gate")):
            rejects(lambda: run(empty), "final metrics.json absent")
            (f/"metrics.json").write_text("{}")
            rejects(lambda: run(empty), "final audit.json absent")
    with TemporaryDirectory(dir=HERE) as tmp:
        root = Path(tmp)
        data = exercise(fixture(root, work), root)
        print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
