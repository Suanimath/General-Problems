"""Compare the same archived LES spectra against both DNS time steps."""
from refine import (COUNTS, FRAMES, HERE, TIMES, byte_sha, file_sha, geometry,
                    manifest, shells, verify_sources)

import argparse
from csv import DictReader, DictWriter
import json
from pathlib import Path

import numpy as np

MODELS = ("ngm4", "ngm6", "visible", "band")
METRICS = ("mean_E", "mean_Z")
WEIGHTS = np.array([1, 2, 2, 2, 2, 1])/10
OUT = HERE/"data"
ARCHIVE = HERE.parent/"rollout"/"holdout"
GPU_CHECK = HERE.parent/"gpu"/"validation.json"


def write_csv(name, rows):
    path = OUT/name
    with path.open("w", newline="") as handle:
        writer = DictWriter(handle, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def decode(path):
    return json.loads(path.read_text())


def require(check, context):
    if not check:
        raise ValueError(context)


def history(record, steps):
    require(record["status"] == "complete" and record["attempted"] == steps
            and record["dt"] == .25/steps, "Incomplete or different trajectory")
    trace = record["trace"]
    np.testing.assert_allclose([v["t"] for v in trace], TIMES, atol=1e-15, rtol=0)
    np.testing.assert_array_equal([v["step"] for v in trace], np.arange(6)*(steps//5))
    return np.array([[[row["shell"][c+str(k)] for k in range(92)] for c in "EZ"]
                     for row in trace])


def archive(frame):
    """Verify both source and output fingerprints before using any archived score."""
    folder = ARCHIVE/f"frame_{frame:02}"
    done = decode(folder/"complete.json")
    files = ("input.json", "dns.json", *(f"{n}_main.json" for n in MODELS))
    for name in files:
        require(file_sha(folder/name) == done["files"][name], f"Corrupted file {name}")
    init = decode(folder/"input.json")
    inputs = manifest("inputs")
    expected = manifest("sources")
    if frame == 19:
        for name in ("gpu_holdout.py", "../gpu/reproduce.py", "../gpu/cuda_solver.py",
                     "../gpu/verify.py", "../gpu/validation.json"):
            expected[name] = file_sha(ARCHIVE.parent/name)
        check = decode(GPU_CHECK)
        require(init["setup"]["backend"] == done["backend"] == "cuda-graph"
                and init["setup"]["validation_sha256"] == done["validation_sha256"]
                == file_sha(GPU_CHECK)
                and init["setup"]["validation_cpu_sha256"] == check["cpu_archive_sha256"]
                == file_sha(ARCHIVE/"frame_00"/"complete.json")
                and check["short"]["status"] == "passed", "GPU validation mismatch")
    require(init["setup"]["sources"] == expected
            and init["setup"]["protocol"] == "faac7e4"
            and init["setup"]["file_sha256"] == inputs["Case1-test.mat"]
            and init["info"]["raw_sha256"] == inputs[f"frame_{frame:02}"]
            and init["info"]["frame"] == frame
            and init["id"] == done["id"], "Archive input mismatch")
    dns = decode(folder/"dns.json")
    require(dns["id"] == done["id"] and dns["field_stack_id"] == done["reference_id"]
            and dns["n"] == 1024, "Archive reference changed")
    orig = history(dns, 2000)
    preds = {}
    for method in MODELS:
        run = decode(folder/f"{method}_main.json")
        require(run["id"] == done["id"] and run["method"] == method
                and run["steps"] == 500 and run["budget"] == "main"
                and run["trace"][0]["field_id"] == init["w0_id"]
                and run["ref_id"] == done["reference_id"], f"Wrong {method} prediction")
        spec = history(run, 500)
        np.testing.assert_array_equal(spec[0], orig[0])
        vals = error(mean(spec), mean(orig))
        np.testing.assert_allclose(vals, [run[k] for k in METRICS], rtol=1e-11, atol=1e-15)
        preds[method] = mean(spec)
    return init, dns, orig, preds


def mean(spectra):
    require(spectra.shape == (6, 2, 92) and np.isfinite(spectra).all()
            and np.min(spectra) >= 0, "Invalid shell spectra")
    return np.sum(spectra[:, :, 1:65]*WEIGHTS[:, None, None], axis=0)


def magnitude(x):
    return np.linalg.norm(x, axis=-1)


def error(x, y):
    return magnitude(x-y)/magnitude(y)


def field_difference(a, b):
    """Full projected field, including square corners beyond shell #64."""
    q, counts = geometry(len(a))
    iq = np.divide(1., q, out=np.zeros_like(q), where=q > 0)
    def norms(v):
        z = abs(v)**2*counts
        return np.sqrt([(z*iq).sum(), z.sum()])
    return norms(b-a)/norms(a)


def observations(scratch, frame, init, dns, original):
    fields = {}
    rows, modes, traces = [], [], []
    for steps in sorted(COUNTS):
        if steps == 2000:
            path = ARCHIVE.parent/"tmp"/"holdout"/(init["id"]+".npy")
            values = np.load(path, allow_pickle=False)
            require(byte_sha(values) == dns["field_stack_id"], "Archive field stack mismatch")
            require(all(byte_sha(w) == row["field_id"]
                        for w, row in zip(values, dns["trace"], strict=True)),
                    "Archive field checksum mismatch")
            spec = original
            backend = dns.get("backend", "cpu-fftw")
            timing = dict(cpu_s=dns.get("cpu_s", ""), gpu_s=dns.get("gpu_s", ""),
                          wall_s=dns["wall_s"])
            peak = ""  # The CPU mainline did not archive a per-step maximum.
        else:
            path = scratch/f"frame_{frame:02}_{steps}.npz"
            with np.load(path, allow_pickle=False) as obj:
                key = (file_sha(HERE/"refine.py"), init["info"]["spectrum_sha256"],
                       str(frame), str(steps))
                require(tuple(obj["identity"]) == key and int(obj["start"]) == steps,
                        f"Wrong checkpoint metadata {path}")
                values, spec = obj["fields"], obj["spectra"]
                backend = "cpu-fftw"
                timing = dict(cpu_s=float(obj["cpu"]), gpu_s="", wall_s=float(obj["wall"]))
                peak = float(obj["peak"])
        require(values.shape == (6, 128, 65) and values.dtype == np.complex128
                and byte_sha(values[0]) == init["w0_id"]
                and not values[:, :, 64].any() and not values[:, 64].any()
                and not values[:, 0, 0].any(), "Field validation failed")
        np.testing.assert_allclose(spec, np.stack([shells(w) for w in values]),
                                   rtol=1e-13, atol=1e-16)
        rows.append(dict(frame=frame, steps=steps, dt=.25/steps, status="complete",
                         source="main" if steps == 2000 else "refine", backend=backend,
                         max_mode=peak, **timing, projected_sha256=byte_sha(values)))
        fields[steps] = values
        for t, level in zip(TIMES, spec):
            for k, (e, z) in enumerate(level.T):
                modes.append(dict(frame=frame, steps=steps, t=t, shell=k, E=e, Z=z))
    for i, (coarse, fine, row) in enumerate(zip(fields[2000], fields[4000], dns["trace"])):
        vel, vort = field_difference(coarse, fine)
        e, z = error(shells(fine)[:, 1:65], shells(coarse)[:, 1:65])
        traces.append(dict(frame=frame, t=TIMES[i], velocity=vel, vorticity=vort,
                           rel_E=e, rel_Z=z, archive_match=int(byte_sha(coarse) == row["field_id"]),
                           archive_max_abs_shell=np.max(abs(shells(coarse)-original[i])),
                           coarse_sha256=byte_sha(coarse), fine_sha256=byte_sha(fine)))
    return rows, modes, traces


def load_shells():
    spectra = {(f, n): np.full((6, 2, 92), np.nan) for f in FRAMES for n in COUNTS}
    with (OUT/"shells.csv").open(newline="") as handle:
        for r in DictReader(handle):
            s = spectra[int(r["frame"]), int(r["steps"])]
            t, k = float(r["t"]), int(r["shell"])
            i = np.where(TIMES == t)[0].item()
            require(0 <= k < 92 and np.isnan(s[i, 0, k]), "Duplicate or out of range")
            s[i, :, k] = float(r["E"]), float(r["Z"])
    return spectra


def divide(a, b):
    return a/b if b != 0 else ""


def gap_row(frame, metric, model, g0, g1, r, tight="", directional=""):
    return dict(frame=frame, metric=metric, comparator=model,
                gap_coarse=g0, gap_fine=g1, gap_shift=g1-g0, ref_rel=r,
                ref_over_gap=divide(r, abs(g0)), abs_shift_over_gap=divide(abs(g1-g0), abs(g0)),
                sign_flip=int(g0*g1 < 0), tied=int(g0*g1 == 0),
                squared_bound=tight, squared_fraction=directional)


def gap(frame, metric, model, x, b, c, f):
    """Changes in the squared-distance gap are exactly linear in f-c."""
    g0, g1 = error(x, c)-error(b, c), error(x, f)-error(b, f)
    a, d = x-b, f-c
    # Difference of squares by polarization avoids subtracting two large squares.
    dc = np.dot(a, (x-c)+(b-c))
    df = np.dot(a, (x-f)+(b-f))
    shift = 2*np.dot(a, d)
    bound = 2*magnitude(a)*magnitude(d)
    np.testing.assert_allclose(dc-shift, df, rtol=2e-11,
                               atol=1e-13*(abs(dc)+abs(df)+bound))
    return gap_row(frame, metric, model, g0, g1, error(f, c),
                   divide(bound, abs(dc)), divide(shift, dc))


def score(spectra, archives):
    scores, gaps = [], []
    for frame in FRAMES:
        _, _, original, preds = archives[frame]
        c, f = (mean(spectra[frame, n]) for n in sorted(COUNTS))
        held = mean(original)
        for name, x in preds.items():
            e0, e1 = error(x, c), error(x, f)
            for j, metric in enumerate(METRICS):
                scores.append(dict(frame=frame, metric=metric, model=name, coarse=e0[j],
                                   fine=e1[j], shift=e1[j]-e0[j], archived=error(x, held)[j]))
                if name != "band":
                    gaps.append(gap(frame, metric, name, x[j], preds["band"][j], c[j], f[j]))
    for name in MODELS:
        for metric in METRICS:
            def average(rows, key, field):
                return np.mean([r[field] for r in rows if r[key] == name and
                                r["metric"] == metric and r["frame"] in FRAMES])
            scores.append(dict(frame="mean", metric=metric, model=name,
                               **{key: average(scores, "model", key)
                                  for key in ("coarse", "fine", "shift", "archived")}))
            if name != "band":
                gaps.append(gap_row("mean", metric, name, *(average(gaps, "comparator", key)
                                    for key in ("gap_coarse", "gap_fine", "ref_rel"))))
    return scores, gaps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scratch", type=Path, nargs="?", help="omit to check the archived shell CSV")
    p.add_argument("--check-fine", type=Path, help="compare fresh 4000-step references with CSV")
    args = p.parse_args()
    if args.scratch and args.check_fine:
        p.error("Select either export or verification")
    verify_sources()
    archives = {f: archive(f) for f in FRAMES}
    if args.scratch:
        meta = decode(args.scratch/"preflight.json")
        require(meta["plan"] == file_sha(HERE/"PLAN.md")
                and meta["driver"] == file_sha(HERE/"refine.py"), "Plan or driver changed")
        meta.update(update=file_sha(HERE/"UPDATE.md"), fine_entry=file_sha(HERE/"fine.py"),
                    gpu_validation=file_sha(GPU_CHECK))
        before = args.scratch/"before_transition.json"
        if before.exists():
            initial = decode(before)
            require(initial["driver"] == meta["driver"], "Different driver before transition")
            meta["small_grid_before_transition"] = initial["small_grid"]
        records = [observations(args.scratch, f, *archives[f][:3]) for f in FRAMES]
        OUT.mkdir(exist_ok=True)
        (OUT/"checks.json").write_text(json.dumps(meta, indent=2)+"\n")
        for i, name in enumerate(("runs.csv", "shells.csv", "fields.csv")):
            write_csv(name, [r for record in records for r in record[i]])
    spectra = load_shells()
    for frame, (_, _, original, _) in archives.items():
        np.testing.assert_array_equal(spectra[frame, 2000], original)
        if args.check_fine:
            with np.load(args.check_fine/f"frame_{frame:02}_4000.npz",
                         allow_pickle=False) as obj:
                fresh = np.stack([shells(w) for w in obj["fields"]])
            stored = spectra[frame, 4000]
            delta = np.max(error(fresh, stored))
            print(f"Frame {frame} largest relative shell-vector deviation {delta:.4e}")
            require(delta < 1e-10, "Replayed reference differs from archive")
    scores, gaps = score(spectra, archives)
    for name, rows in (("scores.csv", scores), ("gaps.csv", gaps)):
        if args.scratch:
            write_csv(name, rows)
        else:
            with (OUT/name).open(newline="") as handle:
                saved = list(DictReader(handle))
            require(len(rows) == len(saved), f"Wrong row count in {name}")
            for expected, stored in zip(rows, saved):
                require(expected.keys() == stored.keys(), "CSV header changed")
                for key, v in expected.items():
                    if isinstance(v, str):
                        require(v == stored[key], f"Wrong {key}")
                    else:
                        np.testing.assert_allclose(v, float(stored[key]), rtol=1e-11, atol=1e-15)
    print(f"Verified {len(scores)} error summaries and {len(gaps)} gap summaries")
    print("Max difference from archived errors",
          max(abs(r["coarse"]-r["archived"]) for r in scores))
    for row in gaps:
        if row["frame"] == "mean":
            print(row["metric"], row["comparator"], "gap", row["gap_coarse"],
                  "to", row["gap_fine"], "reference/gap", row["ref_over_gap"])


if __name__ == "__main__":
    main()
