"""Disposable synthetic fixtures. The production audit never imports the main evaluator."""

import contextlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from verify import run
import numpy as np
from contract import (Bundle, HERE, Invalid, digest, GRIDS, SEEDS, SOLVERS, TRIALS,
                      BASES, metadata, read, require, verify_sources)
from fields import replay, project
from aggregate import crossing


def velocity(n, seed):
    y = (np.arange(n)+.5)*2*np.pi/n
    x = y[:, None]
    u = .2+.04*seed+np.sin(2*x)*np.cos(3*y)+.11*np.sin(4*y)
    v = -.3-2*np.cos(2*x)*np.sin(3*y)/3
    return np.stack((u, v), axis=-1)[:, :, None, :].astype(np.float32)


def make_fixture(temporary, source, package):
    # The upstream-pinned team's code is an oracle for a synthetic test only.
    sys.path.insert(0, str(HERE.parent))
    import inputs
    import evaluate
    import spec

    out, cache, ref = temporary/"out", temporary/"cache", temporary/"synthetic.npz"
    first = {f"initial_{s}": velocity(128, s) for s in SEEDS}
    targets = {f"truth_{s}": np.stack([velocity(64, s)]*4) for s in SEEDS}
    np.savez(ref, horizon_times=np.arange(1, 5), **first, **targets)
    bundle = Bundle(out, cache, source, package, ref, digest(ref))
    with patch.object(inputs, "reference_path", return_value=ref):
        inputs.prepare(source, out, cache)
    spec.dump(out/"hardware.json", dict(
        versions={"jax": "0.10.0", "jaxlib": "0.10.0", "exponax": "0.2.0",
                  "equinox": "0.13.8", "jax-cfd": "0.2.1"},
        synthetic=True, inputs=spec.crc(out/"inputs.json"), device="synthetic-4500",
        jax_device="synthetic-4500", shared=True, cuda=13000,
        upstream="230ee5cfab3c6bf5db17f974bab07ad8c7c2c46d",
        precision="FP32 fields, complex64 spectra", transport="in-process, synchronized to host"))
    for n in GRIDS:
        files, clock, seen = {}, [], {}
        for r in TRIALS:
            for s in SEEDS:
                x = np.load(cache/f"v0-{n}-{s}.npy", allow_pickle=False)
                for j, m in enumerate(spec.order(n, r, s)):
                    f = spec.file_name(n, s, m)
                    if not r:
                        alpha = {"exponax": 10, "compact": 4.5, "thin": 1.2, "jax-cfd": 30}.get(
                            m, 5+SOLVERS.index(m)/3)
                        amplitude = np.array([.4, .7, .95, 1.], np.float32)*(
                            alpha*(1+.02*(s-6))/n)
                        v = x[None]*(1+amplitude[:, None, None, None, None])
                        if ((m == "plain" and n == 32 and s == 6)
                            or (m == "strong" and n == 64 and s == 7)
                            or (m == "nodrain" and s == 5)
                            or (m == "full" and n == 256 and s >= 6)):
                            v[2, 0, 1, 0, 0] = np.nan  # t=4 is finite, still scored as failed
                        if m == "nocap" and n == 32 and s == 6:
                            v[1] *= -4  # cap is not a failure
                        np.save(cache/f, v, allow_pickle=False)
                        files[f] = spec.crc(cache/f)
                        seen[f] = (spec.data_id(v), bool(np.isfinite(v).all()))
                    factor = .70 if m == "compact" else 1 + .02*SOLVERS.index(m)
                    setup = .005 if (not r and s == 5) else 0.
                    wall = .001*n*factor*(1+.02*r+.01*s+.003*j)+setup
                    clock.append(dict(grid=n, repeat=r, seed=s, slot=j, solver=m, input=spec.data_id(x),
                                      output=seen[f][0], wall_s=wall,
                                      plan_s=None if m in BASES else setup, identical=True,
                                      finite=seen[f][1]))
        times = out/f"times-{n}.csv"
        spec.save(times, clock)
        spec.dump(out/f"seal-{n}.json", dict(times=spec.crc(times), files=files, calls=len(clock)))
    spec.dump(out/"complete.json", {k: spec.crc(out/k) for k in
              ["inputs.json", "hardware.json", *(f"seal-{n}.json" for n in GRIDS)]})
    with patch.object(evaluate, "reference_path", return_value=ref), contextlib.redirect_stdout(io.StringIO()):
        evaluate.score(source, out, cache)
    return bundle


def rejects(call, expected):
    try:
        call()
    except Invalid as exc:
        require(expected in str(exc), ("wrong exception", expected, str(exc)))
    else:
        raise AssertionError(f"did not reject {expected}")


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    root = p.parse_args().work/"mosaic"
    source, package = root/"upstream", root/"vendor_tmp/exponax"
    # Negative control at the gate, even if input paths do not exist.
    with TemporaryDirectory(dir=HERE) as tmp:
        folder = Path(tmp)
        empty = Bundle(folder, folder/"absent", source, package, folder/"absent")
        with patch.object(np, "load", side_effect=AssertionError("touched data before gate")):
            rejects(lambda: run(empty), "final metrics.json absent")
            (folder/"metrics.json").write_text("{}")
            rejects(lambda: run(empty), "final audit.json absent")
    for n in GRIDS:
        error = abs(project(velocity(128, 5), n)-velocity(n, 5)).max()
        require(error < 4e-7, ("analytic cell centers", n, error))
    nyquist = np.zeros((32, 32, 1, 2), dtype=np.float32)
    nyquist[::2, :, 0, 0], nyquist[1::2, :, 0, 0] = 1, -1
    require(abs(project(nyquist, 64)).max() < 1e-13, "source Nyquist")
    require(abs(project(nyquist, 32)-nyquist).max() == 0, "equal grids")
    require(abs(crossing([(32, .2, 1, False), (64, .05, 4, False)])["seconds"]-2) < 1e-13,
            "logarithmic interpolation")
    require(crossing([(32, .2, 1, False), (64, 0, 4, False)])["seconds"] == 4,
            "zero error crossing")
    with TemporaryDirectory(dir=HERE) as tmp:
        b = make_fixture(Path(tmp), source, package)
        report = run(b)
        json.dumps(report, allow_nan=False)
        require(report["calls"] == 1152 and report["frames"] == 576, "inventory")
        solvers = report["solvers"]
        require(solvers["plain"]["passed"] and not solvers["strong"]["passed"], "32 vs 64 gate")
        require(solvers["thin"]["status"] == "coarsest" and
                solvers["jax-cfd"]["status"] == "not_reached" and
                solvers["nodrain"]["status"] == "diverged", "edge statuses")
        require(solvers["full"]["grids"][256]["seconds_per_time"] is None, "both warm seeds failed")
        require(report["primary"]["exponax"]["unambiguous_success"], "synthetic primary")
        require(solvers["plain"]["grids"][32]["seeds"][1]["t4"] == 2, "failure propagation")
        require(solvers["nocap"]["grids"][32]["seeds"][1]["t4"] < 2, "finite cap")
        pins = verify_sources(b)
        h, _, files, _, outputs, _ = metadata(b, pins)
        first_file = b.cache/"exponax-32-5.npy"
        with first_file.open("ab") as stream:
            stream.write(b"tampered")
        rejects(lambda: replay(b, pins, h, files, outputs), "raw file SHA")
        timing = b.out/"times-32.csv"
        lines = timing.read_text().splitlines()
        lines[1], lines[2] = lines[2], lines[1]
        timing.write_text("\n".join(lines)+"\n")
        rejects(lambda: metadata(b, pins), "corrupt clock")
        # A newly signed but semantically inconsistent call order must still fail.
        seal, complete = b.out/"seal-32.json", b.out/"complete.json"
        seal.write_text(json.dumps({**read(seal), "times": digest(timing)}))
        complete.write_text(json.dumps({**read(complete), seal.name: digest(seal)}))
        rejects(lambda: metadata(b, pins), "call order")
        print(json.dumps(dict(synthetic=True, checked_csv_rows=report["checked_csv_rows"],
                              max_difference=report["diagnostics"]["max_difference"],
                              calls=report["calls"], frames=report["frames"],
                              negative_controls=["missing final metrics", "missing audit",
                                                 "tampered raw field", "tampered time",
                                                 "re-signed invalid schedule"]), indent=2))


if __name__ == "__main__":
    main()
