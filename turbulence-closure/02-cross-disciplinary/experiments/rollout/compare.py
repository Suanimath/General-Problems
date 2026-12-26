"""Recompute same-clock comparisons after generating fresh train-frame runs."""
import csv
import json
from pathlib import Path
import numpy as np

from run import CACHE, OUT, save_rows, shells
from solver import Grid, LES

TARGET = Grid(LES)


def rows(suffix):
    with (OUT/suffix).open(newline="") as f:
        return list(csv.DictReader(f))


def discrepancy(w, truth):
    g = TARGET
    norm = lambda v, m: np.sqrt(g.dot(v*m, v))
    true_e, true_z = shells(g, truth)
    e, z = shells(g, w)
    sl = slice(1, 65)
    def relative(pred, ref):
        return np.linalg.norm((pred-ref)[sl])/np.linalg.norm(ref[sl])
    return dict(cc=g.dot(w, truth)/(norm(w, 1)*norm(truth, 1)),
                velocity=norm(w-truth, g.iq)/norm(truth, g.iq),
                vorticity=norm(w-truth, 1)/norm(truth, 1),
                E_spectrum=relative(e, true_e), Z_spectrum=relative(z, true_z),
                E_total=(e.sum()-true_e.sum())/true_e.sum(),
                Z_total=(z.sum()-true_z.sum())/true_z.sum())


def summarize(meta):
    label = meta["label"]
    history = rows(label+"_history.csv")
    spectra = rows(label+"_spectra.csv")
    assert history and len(history) == len(spectra)
    info = dict(label=label, status=meta["status"], last_t=history[-1]["t"],
                cpu_s=meta["cpu"], wall_s=meta["wall"], ms_step=1000*meta["cpu_step"],
                steps_10s=int(10/meta["cpu_step"]), peak_mib=meta["peak_rss_kib"]/1024)
    for col in ["energy", "enstrophy", "e_hi", "z_hi", "tail3", "flatness", "max_abs", "cfl"]:
        vals = np.array([float(row[col]) for row in history])
        info["last_"+col] = vals[-1]
        info["max_"+col] = np.max(vals)
        info["late_"+col] = np.mean(vals[len(vals)//2:])
    for label in ("E", "Z"):
        for key in ("defect", "resolved"):
            col = label+"_"+key
            info["absmax_"+col] = max(abs(float(r[col])) for r in history[1:])
        info["sample_"+label+"_sgs"] = np.mean([float(r[label+"_sgs"]) for r in history[1:]])
    for r, s in zip(history, spectra):
        for key, unit in (("energy", "E"), ("enstrophy", "Z")):
            actual = sum(float(s[k]) for k in s if k.startswith(unit))
            assert abs(actual-float(r[key])) < 1e-11
    avg = {k: np.mean([float(row[k]) for row in spectra[len(spectra)//2:]])
           for k in spectra[0] if k.startswith(("E", "Z"))}
    return info, dict(label=meta["label"], **avg)


def window_score(fields, ref, end):
    times = sorted(t for t in fields if t in ref and t <= end)
    if len(times)<3 or times[0] != 0 or times[-1] != end:
        return None
    spectra = {}
    for label, data in (("model", fields), ("ref", ref)):
        series = np.stack([shells(TARGET, data[t]) for t in times])
        spectra[label] = np.trapezoid(series[:, :, 1:65], x=times, axis=0)/end
    pred, true = spectra["model"], spectra["ref"]
    error = np.linalg.norm(pred-true, axis=1)/np.linalg.norm(true, axis=1)
    return dict(end=end, samples=len(times), E_mean=error[0], Z_mean=error[1])


def aligned(methods, refs):
    values, windows = [], []
    for ref in refs:
        with np.load(CACHE/(ref["label"]+".npz")) as archive:
            truth = archive["fields"]
        truth_ts = {round(i*ref["stride"], 10): v for i, v in enumerate(truth)}
        for trial in methods:
            if trial["label"] == ref["label"]:
                continue
            with np.load(CACHE/(trial["label"]+".npz")) as archive:
                data = archive["fields"]
            assert np.max(abs(data[0]-truth[0])) < 1e-13
            fields = {round(i*trial["stride"], 10): v for i, v in enumerate(data)}
            for end in (.25, .5):
                avg = window_score(fields, truth_ts, end)
                if avg:
                    windows.append(dict(reference=ref["label"], model=trial["label"], **avg))
            for i, w in enumerate(data):
                t = round(i*trial["stride"], 10)
                if t > 0 and t in truth_ts:
                    values.append(dict(reference=ref["label"], model=trial["label"], t=t,
                                       **discrepancy(w, truth_ts[t])))
    return values, windows


def build():
    metadata = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
    refs = [m for m in metadata if m["method"] == "dns"]
    summary, averages = [], []
    for m in metadata:
        row, mean = summarize(m)
        summary.append(row)
        averages.append(mean)
    save_rows(OUT/"summary.csv", summary)
    save_rows(OUT/"late_spectra.csv", averages)
    paired, windows = aligned(metadata, refs)
    save_rows(OUT/"windows.csv", windows)
    save_rows(OUT/"comparison.csv", paired)
    for row in paired:
        if row["t"] in (.05, .25, .5) and row["model"].endswith("_main"):
            print(row["reference"], row["model"], row["t"],
                  *(f"{row[key]:.6g}" for key in ("velocity", "vorticity", "E_spectrum", "Z_spectrum")))


if __name__ == "__main__":
    build()
