"""Supplementary diagnostics from the frozen runs. No model selection or reruns."""
import json
import math
import statistics as st

import audit_holdout as audit

KEYS = ("E", "Z")
BANDS = ("low", "high", "full", "time_error", "frozen")
METRICS = tuple(key+"_"+band for key in KEYS for band in BANDS)


def weighted(x):
    a,b,c,d,e,f = x
    return math.fsum((a/2,b,c,d,e,f/2))/5


def windows(trace, key):
    end = max(int(k[1:]) for k in trace[0]["shell"] if k.startswith(key))
    return [weighted([t["shell"][key+str(j)] for t in trace]) for j in range(1,end+1)]


def fraction(x):
    return math.fsum(y*y for y in x[:32])/math.fsum(y*y for y in x[:64])


def breakdown(root, r):
    tag = "main" if r["reused_ngm6"] else r["regime"]
    model = json.loads((root/(r["method"]+"_"+tag+".json")).read_text())
    dns = json.loads((root/"dns.json").read_text())
    result = {k:r[k] for k in ("frame","regime","method")}
    for key in KEYS:
        x = windows(model["trace"], key)
        y = windows(dns["trace"], key)
        result[key+"_low"] = audit.relative(x[:32], y[:32])
        result[key+"_high"] = audit.relative(x[32:64], y[32:64])
        result[key+"_full"] = audit.relative(x, y)
        result[key+"_time_error"] = weighted([t["error"]["relative_spectrum_"+key] for t in model["trace"]])
        result[key+"_frozen"] = audit.relative(x[:64], y[:64])
        audit.close(result[key+"_frozen"], r["mean_"+key], "primary score", tol=2e-15)
        result[key+"_reference_low_fraction"] = fraction(y)
        result[key+"_residual_low_fraction"] = fraction([a-b for a,b in zip(x,y,strict=True)])
    return result


def summarize(regime, cases):
    out = []
    by_method = {m:{r["frame"]:r for r in cases if r["method"]==m} for m in audit.METHODS}
    for key in METRICS:
        ids = sorted(by_method["band"])
        values = {m:[by_method[m][j][key] for j in ids] for m in audit.METHODS}
        for m in audit.METHODS:
            others = [b for b in audit.METHODS if b != m]
            delta = [values[m][i]-min(values[b][i] for b in others) for i in range(len(ids))]
            out.append(dict(regime=regime,metric=key,method=m,frames=len(ids),
                            mean=st.fmean(values[m]), median=st.median(values[m]),
                            best_cases=sum(x<0 for x in delta), tied_best=sum(x==0 for x in delta),
                            worst_loss=max(delta), worst_frame=ids[delta.index(max(delta))],
                            closest_margin=min(abs(x) for x in delta),
                            mean_minus_oracle=st.fmean(delta)))
    return out


def build():
    ref, rows, samples = audit.collect()
    common = audit.summarize(ref, rows)[-1]
    local, stats, times = [], [], []
    for regime in ("main","work"):
        ids = common[regime]
        if not ids:
            continue
        cases = [breakdown(audit.OUT/f"frame_{r['frame']:02d}", r)
                 for r in rows if r["regime"] == regime and r["frame"] in ids]
        local.extend(cases)
        stats.extend(summarize(regime, cases))
        for method in audit.METHODS:
            for i in range(1,6):
                subset = [x for x in samples if x["regime"]==regime and x["method"]==method
                          and x["frame"] in ids and abs(x["t"]-.05*i)<1e-12]
                audit.require(len(subset)==len(ids), "missing aligned time")
                times.append(dict(regime=regime,method=method,frames=len(ids),t=i/20,
                              **{key:st.fmean(x[key] for x in subset)
                                 for key in ("relative_spectrum_E","relative_spectrum_Z",
                                             "velocity","vorticity","cc")}))
    return local, stats, times


if __name__ == "__main__":
    audit.REPORT.mkdir(parents=True, exist_ok=True)
    for name, table in zip(("robust_frames","robust_summary","time_means"), build(), strict=True):
        audit.save(name, table)
