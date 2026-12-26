"""CPU-only dual-network calendar and charges. No production imports or checkpoint execution."""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import inspect
import os
from pathlib import Path
import sys
from textwrap import dedent

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT, EXP = HERE.parent, HERE.parents[1]
FIXED = {f:h for h,f in (line.split() for line in (HERE/"reviewed.sha256").read_text().splitlines())}
CONTRACT = {f:h for f,h in FIXED.items() if f.startswith("companions/")}
for path in FIXED.keys() - CONTRACT.keys():
    if sha256((EXP/path).read_bytes()).hexdigest() != FIXED[path]:
        raise ImportError("altered independent source "+path)
sys.path.insert(0, str(EXP/"li50"/"independent"))
import panel as li
import contract50 as prior
from panel import (CASE, PRICE, LI_DT, check, close, hash_text, load, rows, digest, np,
                   array_id, bind, counter, tail, paired, match_fields)
import continuity
import observations
import audit50

NET = ("lc","epd")
TAGS = NET+("ladder","low_line","micro","flux","band","low_jh","low_ngm6")
SEED = 2026122712
HASH = dict(lc="e303d3b72a5cca659299b2e5f4c27c899f64db777a81ecc573276697afd98836",
            epd="f230fba01f83fad88232e4df226f2b79d01f85ce0166698d9d0d97e790212d09")
FFT = dict(lc=6, epd=0)
CONV = dict(lc=7, epd=15)


def kernels(tag):
    count = CONV[tag]
    for i in range(count):
        w = 5 if (tag,i)==("epd",13) else 3
        yield [w,w,64 if i else 2,2 if i+1==count else 64]


MAC = {t: 64**2*sum(int(np.prod(s)) for s in kernels(t)) for t in NET}
check(MAC == dict(lc=764411904,epd=2240806912), "nominal convolution MAC")


def variant(f, replacements, **kw):
    """Pin, then specialize an independent function locally. Never execute code from a run."""
    path = Path(inspect.getsourcefile(f)).resolve()
    rel = str(path.relative_to(EXP))
    check("/independent/" in rel and digest(path)==(li.TOOLS|FIXED)[rel], ("tool changed",rel))
    source = dedent(inspect.getsource(f))
    for old,new in replacements.items():
        check(source.count(old)==1, ("independent specialization no longer unique",old))
        source = source.replace(old,new)
    env = dict(f.__globals__,NET=NET,**kw)
    exec(compile(source,str(path)+"[companions]","exec"),env)
    return env[f.__name__]


def configuration(case,parent,h):
    selected = {j["tag"]:j for j in parent["jobs"]}
    n = (285*case.horizon+1)//2
    entries = [dict(li.LI,tag=t,family="native") if t in NET else selected[t] for t in TAGS]
    arch = {t:dict(sha=HASH[t],step=LI_DT,conv=CONV[t],step_mac=MAC[t],
                   mac_total=MAC[t]*n*case.count) for t in NET}
    return dict(group=asdict(case),primary="ladder",comparators=list(NET),seed=SEED,
                detail=list(TAGS),jobs=entries,architecture=arch,learned_steps=n,
                precision=32,li50=h,solve=CONTRACT["companions/REGISTER.md"])


def steps(j,t):
    return (285*t+1)//2 if j["tag"] in NET else li.steps(j,t)


def schedule(j):
    return (142.5,0) if j["tag"] in NET else li.schedule(j)


def charge(j,n,t,length):
    if j["tag"] not in NET:
        return li.charge(j,n,t,length)
    count = FFT[j["tag"]]*(steps(j,t+length)-steps(j,t))+2*length+2*(t==0)
    return (count*PRICE,)*2


def health(case,j,records,ids):
    tag = j["tag"]
    if tag not in NET:
        check(all(not r["checked_steps"] and not r["nonfinite"]
                  and int(r["extra_batches"])==0 for r in records), (tag,"spectral counters"))
        return li.health(case,j,records,ids)
    total = steps(j,case.horizon)
    failures = []
    for r,item in zip(records,ids,strict=True):
        f = int(r["failed_step"])
        check(all(r[k]==str(v) for k,v in item.items()) and r["peak_is_bound"]=="True"
              and 0<=f<=total and int(r["steps_done"])==(f or total)
              and (float(r["failed_time"])==f*LI_DT if f else not r["failed_time"])
              and (float(r["peak"])==1.e120 if f else 0<float(r["peak"])<=1.e4)
              and not any(r[k] for k in ("attempts","largest_excess","requests","max_correction"))
              and 0<=int(r["checked_steps"])<=int(r["extra_batches"])<=total
              and 0<=int(r["nonfinite"])<=bool(f), (tag,item["trajectory"],"native outcome"))
        failures.append(f)
    return np.asarray(failures,dtype=int)


frequency = bind(li.frequency,schedule=schedule)
ledger_base = variant(li.ledger,{'if tag == "li":':'if tag in NET:',
                                 '6*n+2*case.horizon':'FFT[tag]*n+2*case.horizon'},
                      FIRST=SEED,health=health,schedule=schedule,frequency=frequency,
                      steps=steps,charge=charge,FFT=FFT)
restarts = variant(prior.restarts,{'r["tag"] == "li"':'r["tag"] in NET'})


def ledger(case,folder,run,jobs):
    tracks,clocks,failures,costs = ledger_base(case,folder,run,jobs)
    final = np.random.default_rng(SEED+len(case.chunks())-1).permutation(list(jobs))
    check([r["tag"] for r in rows(folder/"tracks.csv")]==np.repeat(final,case.count).tolist(),
          "final slot order")
    for tag,j in jobs.items():
        prev = 0
        for r in clocks[tag]:
            t,n = int(r["start"]),int(r["frames"])
            count = int(r["extra_batches"])
            change = count-prev
            bill = (charge(j,case.n,t,n)[0]+2*change*PRICE)*case.count
            check(0<=change<=steps(j,t+n)-steps(j,t) and (tag in NET or not count)
                  and close(bill,r["measured_fft"]), (tag,t,"conditional transform cost"))
            prev = count
        check(all(int(r["extra_batches"])==prev for r in tracks[tag]), (tag,"terminal count"))
    return tracks,clocks,failures,costs


def graphs(case,jobs,costs,clocks):
    spectral = {t:jobs[t] for t in TAGS if t not in NET}
    report = li.graph_totals(case,spectral,costs)
    report["totals"].pop("li")
    # LC and LI have the same lower transform tariff, but distinct architectures.
    report["cost_by_prefix_vs_lc"] = report.pop("cost_by_prefix")
    for tag in NET:
        n = steps(jobs[tag],case.horizon)
        extra = int(clocks[tag][-1]["extra_batches"])
        f,i = n*(FFT[tag]//2)+2*case.horizon, n*(FFT[tag]//2)+2
        total = (f+i+2*extra)*PRICE*case.count
        billed = sum(float(r["measured_fft"]) for r in clocks[tag])
        check(close(total,billed) and close((f+i)*PRICE*case.count,costs[tag]["fft_units"]),
              (tag,"aggregate transforms"))
        report["totals"][tag] = dict(native_steps=n,mac_per_step=MAC[tag],mac_batch=MAC[tag]*n*case.count,
             forward_2d=f,inverse_2d=i,extra_batches=extra,extra_forward_2d=2*extra,measured_fft=billed,
             lower_per_member=f+i,charged_with_diagnostics_per_member=f+i+2*extra,
             odd_observations=(case.horizon+1)//2,even_observations=case.horizon//2)
    return report
