"""Independent marginal and paired summaries for the two locked windows."""
from collections import defaultdict
import math
import numpy as np
from scipy.special import betaincinv

from sweep_contract import DRAWS, ensure
from sweep_fields import METRICS, SCALARS, distance, errors


def frequency(indices, n):
    """Histogram per bootstrap replicate, without resampling trajectory columns separately."""
    rows = indices.shape[0]
    flat = (indices + np.arange(rows)[:,None]*n).ravel()
    return np.bincount(flat, minlength=rows*n).reshape(rows,n).astype(float)


def draws(n, reps):
    ids = np.random.Generator(np.random.PCG64(251226)).integers(0,n,size=(reps,n))
    return frequency(ids, n)/n


def clock_weights(n, cuts, reps):
    matrix = np.empty((reps,n))
    limits = [0,*cuts,n]
    for first, last in zip(limits, limits[1:]):
        m = last-first
        width = min(4,m)
        rng = np.random.Generator(np.random.PCG64(261226+first))
        anchors = rng.integers(0,m,size=(reps,math.ceil(m/width)))
        indices = (anchors[:,:,None]+np.arange(width))%m
        matrix[:,first:last] = frequency(indices.reshape(reps,-1)[:,:m], m)
    return matrix


def binary_p(rescued, new):
    n = rescued+new
    tail = sum(math.comb(n,i) for i in range(min(rescued,new)+1))/2**n
    return min(1.,2*tail)


def bands(tag, a, b, k):
    x, y = a[:,0,1:k+1], b[:,0,1:k+1]
    den = np.sum(y*y, axis=1)
    for kind, lo, stop in (("all",0,k),("low",0,4),("middle",4,k//2),("upper",k//2,k)):
        u,v = (np.log(np.maximum(t[:,lo:stop], 1.e-30)) for t in (x,y))
        shift = u-v
        mse = np.mean(shift**2, axis=1)
        bias = np.mean(shift.mean(axis=0)**2)
        var_x, var_y = np.var(u, axis=0).mean(), np.var(v, axis=0).mean()
        var = np.var(shift, axis=0).mean()
        if len(x) > 1:
            ix,jx = np.triu_indices(len(x), 1)
            between = np.mean((v[ix]-v[jx])**2, axis=1)
            vals = float(np.mean(np.sqrt(between))),float(np.median(np.sqrt(between))),between.mean()
        else:
            vals = None, None, None
        contributions = np.sum((x[:,lo:stop]-y[:,lo:stop])**2, axis=1)/den
        yield dict(tag=tag, band=kind, lo=lo+1, hi=stop, successes=len(x),
                   mean_log_E=np.mean(np.sqrt(mse)), log_contribution=mse.mean()*(stop-lo)/k,
                   energy_contribution=contributions.mean(), log_mse=mse.mean(), log_bias_sq=bias,
                   model_var=var_x, truth_var=var_y, cross_cov=(var_x+var_y-var)/2,
                   randomized_log_mse=bias+var_x+var_y, log_bias=shift.mean(),
                   unpaired_ref=vals[0],reference_median=vals[1],unpaired_ref_mse=vals[2])


def marginal(w, data, failures, tracks):
    k = w.n//2
    scores, individual, averages, pooled, profile = {}, [], [], [], []
    truth = data["public"]
    for tag, group in data.items():
        failed = failures[tag]
        ok = ~failed
        n, f = int(ok.sum()), int(failed.sum())
        low = betaincinv(f,n+1,.025) if f else 0.
        high = betaincinv(f+1,n,.975) if n else 1.
        rec = tracks.get(tag, ())
        timings = [float(r["failed_time"]) for r in rec if r["failed_time"]]
        projects = [int(r["rescales"]) for r in rec]
        item = dict(tag=tag,successes=n,failures=f,rate=f/w.count,rate_lo=low,rate_hi=high,
                    first_failure=min(timings, default=None),projected=sum(v>0 for v in projects),
                    projects=sum(projects),min_factor=min((float(r["min_factor"]) for r in rec),
                                                        default=1.))
        vals = errors(group, truth, k)
        scores[tag] = vals
        for name, vector in vals.items():
            ensure(np.isfinite(vector[ok]).all(), "Invalid score on a successful trajectory")
            item[name] = float(np.mean(vector[ok])) if n else None
        for i, member in enumerate(w.members()):
            individual.append(dict(tag=tag,trajectory=member,success=bool(ok[i]),
                    **{key:v[i] if ok[i] else None for key,v in vals.items()}))
        pooled_loss = dict.fromkeys(METRICS)
        if n:
            x, y = (source["spectrum"][ok,0] for source in (group,truth))
            profile.extend(bands(tag,x,y,k))
            a,b = x.mean(axis=0),y.mean(axis=0)
            pooled_loss = distance(a,b,k)
            for shell in range(a.shape[-1]):
                pooled.append(dict(tag=tag,shell=shell,E=a[0,shell],Z=a[1,shell],
                                   ref_E=b[0,shell],ref_Z=b[1,shell]))
        item.update({"pooled_"+key:val for key,val in pooled_loss.items()})
        averages.append(item)
    return scores, dict(scores=individual,means=averages,bands=profile,pooled=pooled)


def pairs(w, jobs, cfg, losses, failures, costs, blocks, reps=DRAWS):
    """Produce all directed comparisons, preserving the list of registered controls."""
    risk, changes, bootstrap = [], [], defaultdict(list)
    tags = list(jobs)
    fail_draw = draws(w.count,reps) @ np.column_stack([failures[t] for t in tags])
    walls = np.column_stack([[float(row["wall_s"]) for row in blocks[t]] for t in tags])
    chunks = w.chunks()
    resampled = {}
    details = (*METRICS,"omega1","early_log_E","late_log_E",
               *(s+"_abs" for s in SCALARS), *(s+"_drift_abs" for s in SCALARS[:4]))
    for i,tag in enumerate(tags):
        f = failures[tag]
        for j,base in enumerate(tags):
            if i == j:
                continue
            g = failures[base]
            ok = ~(f|g)
            n = int(ok.sum())
            rescued, new = int((~f & g).sum()), int((f & ~g).sum())
            gap = losses[base]["log_E"][ok]-losses[tag]["log_E"][ok]
            wins = rescued+int(np.sum(gap>0))
            losses_n = new+int(np.sum(gap<0))
            low,high = np.percentile(fail_draw[:,j]-fail_draw[:,i], [2.5,97.5])
            mark = tag == cfg["primary"] and base in cfg["comparators"]
            timers = ("wall_s","device_s","fft_units")
            ratios = {k+"_ratio": costs[tag][k]/costs[base][k] for k in (*timers,"job_s")}
            within = all(costs[tag][k] <= costs[base][k] for k in timers)
            duration = (None, None)
            if tag in cfg["detail"]:
                switches = {jobs[t]["pulse"] for t in (tag,base)}
                cuts = tuple(b for b,(start,size) in enumerate(chunks) if b and
                             (start in switches or size != chunks[b-1][1]))
                if cuts not in resampled:
                    resampled[cuts] = clock_weights(len(chunks),cuts,reps) @ walls
                totals = resampled[cuts]
                duration = np.percentile(totals[:,i]/totals[:,j], [2.5,97.5])
            ident = dict(tag=tag,base=base,primary=mark)
            risk.append(dict(**ident,common=n,candidate_failed=int(f.sum()),base_failed=int(g.sum()),
                      rescued=rescued,new_failures=new,exact_two_sided=binary_p(rescued,new),
                      failure_gain=(rescued-new)/w.count,failure_low=low,failure_high=high,
                      **ratios,within=within,wins=wins,losses=losses_n,ties=w.count-wins-losses_n,
                      ordered_fraction=wins/w.count,both_failed=int((f&g).sum()),
                      wall_lo=duration[0],wall_hi=duration[1]))
            if not n:
                continue
            for metric in (details if tag in cfg["detail"] else ("log_E",)):
                x, y = losses[tag][metric][ok], losses[base][metric][ok]
                delta = y-x
                item = dict(**ident,metric=metric,n_pairs=n,candidate=x.mean(),reference=y.mean(),
                            gain=delta.mean(), reduction_pct=100*delta.mean()/y.mean() if y.mean()>0 else None,
                            wins=int((delta>0).sum()),ties=int((delta==0).sum()),
                            losses=int((delta<0).sum()),minimum=delta.min(),maximum=delta.max())
                changes.append(item)
                bootstrap[n].append((item,delta))
    for n,cases in bootstrap.items():
        matrix = draws(n,reps)
        for i in range(0,len(cases),32):
            selected = cases[i:i+32]
            estimates = matrix @ np.column_stack([delta for _,delta in selected])
            limits = np.percentile(estimates,[2.5,97.5],axis=0)
            for j,(item,_) in enumerate(selected):
                item.update(low=limits[0,j],high=limits[1,j])
    return dict(survival=risk,pairs=changes)
