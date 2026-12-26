"""Signed-mode reconstruction, archive checks, and two calendar quadratures."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO

from match_ledger import (ROOT, advances, array_id, check, close, digest, hash_text,
                          load, np, rows)
from reserve_checks import monitor as spectral_monitor
from reserve_fields import Physical, reduce


def near(a, b, label):
    check(a.shape == b.shape and np.allclose(a, b, atol=1.e-13, rtol=5.e-11,
                                            equal_nan=True), label)
    return float(np.max(np.abs(a-b), initial=0.))


def unpack_half(g, field):
    check(np.isfinite(field).all() and field.dtype == np.complex128, "non-finite input")
    check(abs(field[:, :, 0] - field[:, -np.arange(g.n), 0].conj()).max() <= 1.e-10,
          "Hermitian boundary")
    return g.complete(field)


def canonical(case, raw, length):
    """Project the two self-conjugate columns, retaining the exact output byte order."""
    n = case.n
    check(raw.shape == (case.count, length, n, 1+n//2)
          and raw.dtype == (np.complex64 if case.bits == 32 else np.complex128)
          and np.isfinite(raw).all(), "LI archive format")
    a = np.ascontiguousarray(raw.transpose(1, 0, 2, 3), dtype="<c16").copy()
    check(not a[..., 0, 0].any() and not a[..., n//2, :].any() and not a[..., -1].any(),
          "LI mean or Nyquist leakage")
    # The conjugate partner of row i lies on row -i. Use the partner explicitly.
    projected = a[..., (0, n//2)]
    dual = np.roll(projected[..., ::-1, :], 1, axis=-2).conj()
    avg = (projected+dual)*.5
    change = float(np.max(abs(avg-projected)))
    check(change <= 5.e-5 and np.array_equal(avg, avg[..., -np.arange(n), :].conj()),
          "LI discarded more than roundoff")
    a[..., (0, n//2)] = avg
    return a, change


def reduce_both(case, grid, shell, moment, one, truth, bad, first_over):
    reduced = reduce(case, grid, shell, moment, one, truth, bad)
    # Average equally spaced adjacent trapezoids. Even times are relative to
    # the start of this trajectory, not to the public file's frame numbers.
    use = case.even()
    check(len(use) >= 2 and use[0] >= case.burn and use[-1] <= case.horizon, "even grid")
    out = np.full(shell.shape[1:], np.nan)
    if (~bad).any():
        a = np.ascontiguousarray(np.moveaxis(shell[use][:, ~bad], 0, -1))
        out[~bad] = ((a[..., 1:]+a[..., :-1])*.5).mean(axis=-1)
    return dict(**reduced, even=out, first_over=first_over)


def public(case, grid, header, folder, cache):
    path = cache/"reference_inputs.npz"
    check(digest(path) == (folder/"reference_inputs.sha256").read_text().split()[0],
          "incorrect compact reference file")
    with np.load(path, allow_pickle=False) as z:
        check(set(z.files) == {"initial", "first", "shells", "moments"}, "reference arrays")
        w, one, s, m = [z[k] for k in ("initial", "first", "shells", "moments")]
    frames = (case.horizon+1, case.count)
    check(s.shape == (*frames, 2, grid.count) and m.shape == (*frames, 6)
          and s.dtype == m.dtype == np.float64 and w.shape == one.shape ==
          (case.count, case.n, case.n//2+1), "reference shape")
    check(header["input"] == array_id(w) and
          [array_id(x) for x in w] == [v["input"] for v in header["ids"]], "input order")
    grid.check_bins(s.reshape(-1, 2, grid.count), m.reshape(-1, 6))
    for t, field in enumerate((w, one)):
        signed = unpack_half(grid, field)
        sp, mt = grid.sample(signed)
        near(sp, s[t], ("reference shell", t))
        near(mt, m[t], ("reference physical moment", t))
    data = reduce_both(case, grid, s, m, signed, signed, np.zeros(case.count, bool),
                       np.zeros(case.count, int))
    return data, (w, signed, s[0], m[0])


def historical(case, header, folder, ref, previous=None):
    stationary = case.split == "test"
    legacy = previous or (ROOT/"climate"/"results"/"steady64" if stationary
                          else ROOT/"reserve"/"results"/"reserve")
    old = load(legacy/"run.json")
    check(old["source"] == header["source"], "historical input source")
    tracks = [q for q in rows(legacy/"tracks.csv") if q["tag"] == "ngm6"]
    check(len(tracks) == case.count and
          all(q[k] == str(d[k]) for q, d in zip(tracks, header["ids"], strict=True)
              for k in ("trajectory", "input", "raw")), "historical pairing")
    differences = {}
    h = digest(legacy/"statistics.npz")
    check(h == (legacy/"statistics.sha256").read_text().split()[0], "legacy statistics hash")
    with np.load(legacy/"statistics.npz", allow_pickle=False) as z:
        for key in ("spectrum", "moments", "first", "history"):
            theirs = {"spectrum": "shells", "first": "short"}.get(key, key) if stationary else key
            own = ref[key][:, 0] if key == "spectrum" and stationary else ref[key]
            differences[key] = near(own, z["public_"+theirs], ("old public", key))
    refs = rows(folder/"reference.csv")
    check([int(r["trajectory"]) for r in refs] == case.ids and all(hash_text(q["sha"])
          and all(0 <= float(q[k]) < np.inf for k in ("max_field", "max_shell", "max_moment"))
          for q in refs), "reference diagnostics")
    if not stationary:
        check([r["sha"] for r in refs] ==
              [r["sha"] for r in rows(legacy/"reference.csv")], "historical trajectories")
    return dict(archive=legacy.name, sha256=h, max_abs=differences)


def li_monitor(case, job, o, first, right, row, previous, delta):
    total = advances(job, right)
    hit = np.where(first <= total, first, 0)
    speed2 = o[:, 11]
    ok = hit == 0
    check(np.array_equal(o[:, 5], hit)
          and np.array_equal(o[:, 4], np.where(ok, total, hit)), "LI step or failure monitor")
    check(not o[:, [0, 1, 2, 3, 7, 9, 10]].any() and np.all(o[:, 8] == 1)
          and not int(row["projects"]) and np.all(o[:, 12] == delta), "LI diagnostic")
    check(np.all(speed2[~ok] > 1.e8) and np.all(o[~ok, 6] == 1.e120)
          and np.all((speed2[ok] >= 0.) & (speed2[ok] <= 1.e8))
          and np.allclose(14*np.sqrt(speed2[ok]), o[ok, 6], rtol=2.e-15, atol=0.)
          and np.all(o[ok, 6] <= 1.e4), "LI bound or native failure")
    if previous is not None:
        prior = previous[:, 5] != 0
        check(np.all(speed2 >= previous[:, 11]) and np.array_equal(
              speed2[prior], previous[prior, 11]), "LI peak not latched")
    return {4: "steps_done", 5: "failed_step", 6: "peak", 7: "rescales", 8: "min_factor",
            9: "capped", 10: "gap", 11: "max_speed_squared", 12: "roundoff"}


def sample_harmonics(grid, q, ok, cached, moments, peak):
    """Check an entire output against direct real-space moments and signed shells."""
    check(not q[~ok].any(), "nonzero failed trajectory")
    fields = unpack_half(grid, q)
    if ok.any():
        pair = grid.sample(fields[ok])
        for i, (actual, sealed) in enumerate(zip(pair, (cached, moments), strict=True)):
            err = near(actual, sealed[ok], ("predicted reduction", i))
            peak[i] = max(peak[i], err)
            sealed[ok] = actual  # use the independent reductions in the final LI scores
    return fields


def recover(case, grid, job, cache, track, blocks, failures, inputs):
    w, actual, s0, m0 = inputs
    tag = job["tag"]
    learn = tag == "li"
    frames = case.horizon+1
    s = np.empty((frames, *s0.shape))
    m = np.empty((frames, *m0.shape))
    s[0], m[0] = s0, m0
    clocks = advances(job, np.arange(frames))
    over = np.zeros((frames, case.count), bool)
    previous, last, peak = None, w, np.zeros(2)
    censored = 0
    discrepancy = 0.
    for b, ((t, length), row) in enumerate(zip(case.blocks(), blocks, strict=True)):
        right = t+length
        period = slice(t+1, right+1)
        raw = (cache/f"{tag}-{b:03}.npz").read_bytes()
        check(sha256(raw).hexdigest() == row["reduced"], (tag, b, "block file"))
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            keys = {"shells", "moments", "checks", "alive", "monitor", "over"}
            if learn:
                keys.add("li")
            if b == 0:
                keys.add("one")
            check(set(z.files) == keys, (tag, b, "block fields"))
            a, q, control = z["shells"], z["moments"], z["checks"]
            alive, o, marked = z["alive"], z["monitor"], z["over"]
            expected = (failures == 0) | (clocks[period, None] < failures)
            check(o.shape == (case.count, 24) and o.dtype == np.float64 and
                  alive.dtype == marked.dtype == np.bool_ and np.array_equal(alive, expected),
                  (tag, b, "native censoring or shape"))
            check(a.shape == s[period].shape and q.shape == m[period].shape
                  and a.dtype == q.dtype == np.float64 and np.isnan(a[~alive]).all()
                  and np.isnan(q[~alive]).all(), (tag, b, "post-failure observation"))
            censored += int((~alive).sum())
            grid.check_bins(a[alive], q[alive])
            checks = np.array([float(row[k]) for k in
                               ("spectrum_check", "moments_check", "peak_sample", "hermitian")])
            check(control.shape == (length, 4) and np.isfinite(control).all()
                  and np.all(control >= 0) and np.array_equal(control.max(axis=0), checks)
                  and checks[2] <= 1.e4 and checks[3] <= 1.e-10
                  and not control[~alive.any(axis=1)].any(), (tag, b, "diagnostics"))
            # The comparison is made on sealed measurements before rewriting the
            # LI rows. Treat near-threshold roundoff as a separate diagnostic.
            ratios = q[..., :2]/m0[:, :2]
            mask = alive & np.any((ratios <= 0.) | (ratios > 100.), axis=-1)
            check(np.array_equal(mask, marked) and int(marked.sum()) == int(row["exceedances"]),
                  (tag, b, "envelope"))
            over[period] = marked
            if learn:
                fixed, delta = canonical(case, z["li"], length)
                discrepancy = max(discrepancy, delta)
                keys = li_monitor(case, job, o, failures, right, row, previous, delta)
                check(array_id(last) == row["first"] and array_id(fixed[-1]) == row["last"]
                      and array_id(np.concatenate((last[None], fixed))) == row["forecast"],
                      (tag, b, "LI forecast hash"))
                last = fixed[-1].copy()
                if b == 0:
                    check(array_id(fixed[0]) == array_id(z["one"]), "different LI first sample")
                for h, field in enumerate(fixed):
                    sample = sample_harmonics(grid, field, alive[h], a[h], q[h], peak)
                    if b == 0 and h == 0:
                        one = sample
                    check(close(np.max(abs(field)), control[h, 2]) and not control[h, 3],
                          "LI sample diagnostics")
                independent = q[..., :2]/m0[:, :2]
                check(np.array_equal(mask, alive & np.any((independent <= 0.) |
                      (independent > 100.), axis=-1)), "LI threshold sensitive to roundoff")
            else:
                keys = spectral_monitor(case, job, o, failures, right, row, previous)
                if b == 0:
                    # Keep the original sealed reductions for all spectral methods,
                    # after cross-checking this first field in physical coordinates.
                    one = sample_harmonics(grid, z["one"], alive[0], a[0].copy(), q[0].copy(), peak)
            if right == case.horizon:
                for k, col in keys.items():
                    check(np.array_equal(o[:, k], [float(item[col]) for item in track]),
                          (tag, col, "final monitor"))
            previous = o
            s[period], m[period] = a, q

    first_over = over.argmax(axis=0)  # the all-false row at t=0 is a sentinel
    bad = (first_over != 0) | (failures != 0)
    out = reduce_both(case, grid, s, m, one, actual, bad, first_over)
    diagnostics = dict(censored_samples=censored, first_over=int(np.count_nonzero(first_over)),
                       over_frames=int(over.sum()), native_failed=int(np.count_nonzero(failures)),
                       effective_failed=int(bad.sum()), max_shell=peak[0], max_moment=peak[1],
                       full_predictions=learn, worst_roundoff=discrepancy)
    return out, diagnostics
