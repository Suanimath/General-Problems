"""Read time reductions only after score validation. No solver dependencies."""
import hashlib
import numpy as np
from seal import Case, TEST, check, digest, read

K = 46  # rint(sqrt(2)*32)+1 slots, including index zero and empty corners


def close(a, b, label):
    check(a.shape == b.shape and np.allclose(a, b, rtol=5e-11, atol=2e-13),
          ("disagree with official reduction", label))


def whole_member(raw):
    """Real [time,x,y] -> two-cell Gaussian, independent 64x64 shell reduction."""
    size = raw.shape[0]
    k = np.arange(33, dtype=float)[None, :]
    l = np.fft.fftfreq(64, 1/64)[:, None]
    q = k*k + l*l
    iq = np.divide(1., q, out=np.zeros_like(q), where=q != 0)
    filt = np.exp(-q*(4*np.pi/64)**2/24)
    shell = np.rint(np.sqrt(q)).astype(int)
    a, v = np.empty((size, 2, K)), np.empty((size, 6))
    for lo in range(0, size, 16):
        sl = slice(lo, min(size, lo+16))
        x = np.asarray(raw[sl], dtype=np.float64)
        w = np.fft.rfft2(x.swapaxes(1, 2), norm="forward")
        z = np.zeros((len(x), 64, 33), np.complex128)
        z[:, :32, :32] = w[:, :32, :32]
        z[:, -31:, :32] = w[:, -31:, :32]
        z[:, 0, 0] = 0.
        z *= filt
        power = abs(z)**2
        power[:, :, 0] *= .5
        ix = (shell + K*np.arange(len(x))[:, None, None]).ravel()
        for j, values in enumerate((power*iq, power)):
            a[sl, j] = np.bincount(ix, weights=values.ravel(),
                                    minlength=K*len(x)).reshape((-1, K))
        e, enstrophy = a[sl].sum(axis=-1).T
        physical = np.fft.irfft2(z, norm="forward")
        v[sl] = np.stack((e, enstrophy, (power*q).sum(axis=(1, 2)),
                          a[sl, 1, 17:].sum(axis=1)/enstrophy,
                          (physical**4).mean(axis=(1, 2))/(4*enstrophy**2),
                          abs(physical).max(axis=(1, 2))), axis=1)
    return a, v


def reference(c, ledger, work, cache, match_cache=None):
    """Called only from run() with a verified lock. Never load the raw prediction key."""
    if c.name == "whole":
        path = work/"kf"/"v_vort_test.npy"
        check(TEST == ledger["header"]["source"] == digest(path), "incorrect test source")
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        check(x.shape == (30, 500, 256, 256) and x.dtype == "<f4" and x.flags.c_contiguous,
              "unexpected raw test layout")
        ss, mm = [], []
        for i, record in enumerate(ledger["refs"]):
            check(hashlib.sha256(x[i]).hexdigest() == record["sha"], ("wrong track", i))
            sp, st = whole_member(x[i])
            ss.append(sp)
            mm.append(st)
        return np.stack(ss, axis=1), np.stack(mm, axis=1), {"raw": TEST}
    if c.name == "extended":
        ss, mm, stamps = [], [], {}
        obs = read(c.folder/"observations.json")
        for record in ledger["refs"]:
            i = int(record["trajectory"])
            name = cache/"observed"/f"{i:02d}.npz"
            stamp = read(name.with_suffix(".json"))
            h = digest(name)
            check(h == stamp["file"] and stamp["row"]["trajectory"] == i and
                  stamp["row"]["sha"] == record["sha"] and all(
                      stamp["row"][k] == v and str(v) == record[k]
                      for k, v in obs[str(i)].items()), ("invalid reference", i))
            stamps[str(i)] = h
            with np.load(name, allow_pickle=False) as z:
                ss.append(z["spectrum"])
                mm.append(z["moments"])
        return np.stack(ss, axis=1), np.stack(mm, axis=1), stamps
    if c.match:
        peer, directory = c, cache
    else:
        check(c.name == "reserve" and not c.match and match_cache is not None,
              "reserve needs --match-cache from the locked match/reserve")
        peer, directory = Case("match/reserve", c.root), match_cache
    src = directory/"reference_inputs.npz"
    h = digest(src)
    check((peer.folder/"reference_inputs.sha256").read_text().split() == [h, src.name],
          "incorrect match reference file")
    with np.load(src, allow_pickle=False) as z:
        return z["shells"], z["moments"], {peer.key: h}


def recovered(c, ledger, blocks, cache, tag, initial):
    """Prepend the shared t=0 diagnostics to the saved t>=1 reductions."""
    native = np.array([int(r["failed_step"]) for r in ledger["tracks"][tag]])
    lost = np.zeros_like(native)
    ss, mm = [initial[0][None]], [initial[1][None]]
    start = previous = 0
    chain = None
    for b, row in enumerate(blocks):
        n = int(row["frames"])
        stop = start+n
        check(int(row["block"]) == b and int(row["start"]) == start and n > 0
              and int(row["batch"]) == len(c.ids) and (not b or row["first"] == chain),
              ("broken block sequence", tag, b))
        path = cache/f"{tag}-{b:03d}.npz"
        check(digest(path) == row["reduced"], ("wrong cache", path.name))
        time = np.arange(start+1, stop+1)
        steps = (285*time+1)//2 if tag == "li" else previous+np.arange(1, n+1)*int(row["k"])
        check(int(row["steps_done"]) == steps[-1], ("block clock", tag, b))
        expected = (native == 0) | (native > steps[:, None])
        with np.load(path, allow_pickle=False) as a:
            s, q, ok = a["shells"], a["moments"], a["alive"]
            check(ok.dtype == np.bool_ and np.array_equal(ok, expected)
                  and s.shape == (*ok.shape, 2, K) and q.shape == (*ok.shape, 6)
                  and np.isnan(s[~ok]).all() and np.isnan(q[~ok]).all()
                  and np.isfinite(s[ok]).all() and np.isfinite(q[ok]).all(),
                  ("invalid active member", tag, b))
            if c.match:
                over = a["over"]
                ratio = q[:, :, :2]/initial[1][None, :, :2]
                check(np.array_equal(over, ok & ((ratio > 100.) | (ratio <= 0.)).any(axis=2)),
                      ("energy envelope", tag, b))
                found = (lost == 0) & over.any(axis=0)
                lost[found] = start+1+over.argmax(axis=0)[found]
        ss.append(s)
        mm.append(q)
        previous, start, chain = steps[-1], stop, row["last"]
    check(start == c.group["horizon"] and np.all((0 <= native) & (native <= previous)),
          "time coverage")
    if c.match:
        check(np.array_equal(lost, [int(v["first_over"]) for v in ledger["effective"][tag]]),
              "different first overrun")
    check(np.array_equal(ledger["ok"][tag], (native == 0) & (lost == 0)), "failure mask")
    return np.concatenate(ss), np.concatenate(mm)


def trap(a):
    return (a[1:-1].sum(axis=0)+.5*(a[0]+a[-1]))/(len(a)-1)


def verify(c, ledger, official, name, shells, moments):
    good = ledger["ok"][name]
    t, h = c.group["horizon"], c.group["burn"]
    mid = (t+h)//2
    check(shells.shape == (1+t, len(good), 2, K) and moments.shape == (1+t, len(good), 6)
          and shells.dtype == moments.dtype == np.float64, ("shape", name))
    s, q = shells[:, good], moments[:, good]
    check(np.isfinite(s).all() and np.isfinite(q).all() and (s >= 0).all(), "finite successes")
    close(s.sum(axis=-1), q[:, :, :2], "E,Z")
    for label, data in (("spectrum", s), ("moments", q)):
        expected = official[name+"_"+label]
        check(np.isnan(expected[~good]).all(), ("excluded trajectory retained", name))
        close(np.stack([trap(v) for v in (data[h:], data[h:mid+1], data[mid:])], axis=1),
              expected[good], (name, label))
    if good.any():
        close(q.mean(axis=1), official[name+"_history"], (name, "history"))
        e = lambda tag: np.log(np.maximum(official[tag+"_spectrum"][good, 0, 0, 1:33], 1e-30))
        err = np.sqrt(np.mean((e(name)-e("public"))**2, axis=1))
        close(err, np.array([float(r["log_E"]) for keep, r in zip(good, ledger["scores"][name])
                             if keep]), (name, "official trajectory score"))
    return np.stack((q[..., 0], q[..., 1], s[..., 0, 1:5].sum(-1),
                     s[..., 0, 17:33].sum(-1)), axis=-1).swapaxes(0, 1)
