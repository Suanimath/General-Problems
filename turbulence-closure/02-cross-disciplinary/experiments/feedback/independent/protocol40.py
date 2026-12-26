"""Independent reconstruction of the 40 entrant feedback contract and synthetic gates."""

from dataclasses import asdict
from hashlib import sha256
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXP = ROOT.parent
PARENT = EXP/"cascade/locked/next50.json"
LOCK = ROOT/"locked/next50.json"


def pinned(name):
    return {p: h for h,p in (row.split() for row in (HERE/name).read_text().splitlines())}


TOOLS, CODE = pinned("tools.sha256"), pinned("sources.sha256")
for path, expected in {**TOOLS, **CODE}.items():
    if sha256((EXP/path).read_bytes()).hexdigest() != expected:
        raise ValueError("source changed since offline audit freeze: "+path)
sys.path.insert(0,str(EXP/"cascade/independent"))
sys.path.insert(0,str(ROOT/"strain"))
import clocking as c
import audit_tail as tail
import certify as cert
import design
from strain import Closure
from clocking import (prev, check, old, np, load, digest, rows, clock, count,
                      CASE, base, hash_text)
from scipy import fft

FOCUS = ("ladder","jhs22","eki")
PRIMARY = "radial"
RETAINED = ("ladder low_line low_jh low_ngm6 eki square twin_jh twin_jh163 twin_ngm6 "
            "band ngm6 jh flux vector strip clock_edge visible micro ladder_free").split()
DETAIL = ("radial ladder mass merged remainder radial_quick flux jhs22 jhs215 eki "
          "twin_jh twin_jh163 low_line low_ngm6 ngm6 band").split()
PROOF = ("storage.py","variant.py","reference_flow.py","verify_device.py",
         "SPLIT.md","RADIAL.md","REGISTER.md")
STORAGE = ("radial","remainder","mass","merged","radial_free","radial_soft",
           "radial_hard","radial_half","radial_quick")
RESTORE = ("radial","merged","radial_quick","jhs22")


def roster(parent, parent_pin):
    """Use only inherited settings for the selected time step, no new screening."""
    seen = {j["tag"]:j for j in parent["jobs"]}
    check(len(parent["jobs"])==len(seen)==45 and parent["primary"]=="ladder",
          "wrong parent panel")
    jobs = {name:seen[name] for name in RETAINED}
    step = jobs["ladder"]["main"]
    k, cap, m = step["k"], step["cap"], jobs["ladder"]["multiple"]

    def add(tag, options):
        check(tag not in jobs, "duplicate new tag")
        jobs[tag] = design.entry(tag, options, m)

    # Keep the lock's scalar evaluation order. Independently check the scaling
    # against the moment-based closure, which can differ by one rounding unit.
    def amplitude(A):
        ell = math.log(32)
        v = 1./math.pi*(A/2.)**(-3./8.)*(2.*math.sqrt(ell)*(1.-.95/ell))**(-.25)
        check(math.isclose(v, Closure.from_A(64, "JHS", A).C, rel_tol=1.e-14),
              "inconsistent JHS spectral convention")
        return v

    for tag, value in zip(("jhs22","jhs215","jhs2","jhs163","jhs22_free",
                           "jhs24","jhs19","jhs21","jhs23"),
                          (.22,.215,amplitude(2.),amplitude(1.63),.22,.24,.19,.21,.23),
                          strict=True):
        add(tag, dict(design.model("jh", k,cap,2.), strength=value, guard=tag!="jhs22_free"))
    for tag in STORAGE:
        mode = tag if tag in ("mass","merged","remainder") else "radial"
        step_k = k-4 if tag=="radial_quick" else k
        frac = {"radial_soft":1., "radial_hard":1./16}.get(tag,.25)
        add(tag, dict(design.model("ladder",step_k,cap), mode=mode,
                      magnitude=.5 if tag=="radial_half" else 1., fraction=frac, guard=tag!="radial_free"))
    add("eki_free", dict(jobs["eki"]["main"],guard=False))
    for tag, value in (("jhl33",.33),("jhl35",.35)):
        factor = (1.-.95/math.log(32.))**(-1./6.)/math.pi
        add(tag, design.model("jh",k,cap,2.*(factor/value)**4))
    for t, value in (("eki",.32),("eki_free",.32),("jhl33",.33),("jhl35",.35)):
        expected = Closure("JHL",value).equivalent_A(64)
        check(math.isclose(expected,jobs[t]["main"]["A"],rel_tol=1.e-14), ("JHL coefficient",t))
    check(len(jobs)==40 and all(j["tag"]==tag for tag,j in jobs.items()),"roster")
    for tag in [PRIMARY,*FOCUS]:
        check(jobs[tag]["channels"]==4 and jobs[tag]["compressed"] and jobs[tag]["multiple"]==m
              and jobs[tag]["main"]["cap"]==cap and clock(jobs[tag])==(k,6)
              and jobs[tag]["main"]["guard"] and c.charge(jobs[tag])==4*(count(jobs[tag],499)+18),
              ("matched steps and transforms",tag))
    return dict(group=asdict(CASE), primary=PRIMARY, seed=prev.SEED, parent=parent_pin,
                jobs=list(jobs.values()), comparators=[t for t in jobs if t!=PRIMARY],
                split=CODE["feedback/SPLIT.md"], method=CODE["feedback/RADIAL.md"],
                registration=CODE["feedback/REGISTER.md"], detail=DETAIL)


def probe(seed=432):
    # Recreate the synthetic check input, including exact ordering for its receipt.
    n = 64
    raw = np.random.default_rng(seed).standard_normal((n,n))
    w = fft.rfft2(raw, norm="forward", workers=1)
    w[0,0] = 0.
    w[n//2,:] = w[:,n//2] = 0.
    x = np.arange(n//2+1)[None,:]
    y = np.minimum(np.arange(n), n-np.arange(n))[:,None]
    q = (x*x+y*y).astype(float)
    w /= np.sqrt(1.+q/30.)
    w[0,1] += .35+.2j
    return w*np.exp(-((4*np.pi/n)**2/24)*q)


def gate(jobs, rows_, proof, train, hardware):
    """Inspect receipts only. No device code, CUDA or solver invocation."""
    cases = [(tag,phase,i,j[segment]) for tag,j in jobs.items()
             if "strength" in (j["main"] or {}) or "mode" in (j["main"] or {})
             for phase,segment in enumerate(("early","main")) for i in range(3-phase)]
    check(len(rows_)==proof["count"]==len(cases)==90 and
          sorted(t for t,j in jobs.items() if "mode" in (j["main"] or {}))==sorted(STORAGE),
          "unexpected device check set")
    IDs = [old.reserve.array_id(probe()), train["probe"], train["first"]["input"]]
    check(len(set(IDs))==3 and all(hash_text(x) for x in IDs), "probe identity")
    for row,(tag,phase,i,p) in zip(rows_,cases,strict=True):
        expected = dict(tag=tag,phase=phase,probe=i,k=p["k"],guard=p["guard"],input=IDs[i])
        check(all(row[k]==str(v) for k,v in expected.items()) and
              0<=int(row["requests"])<=12 and 0<=float(row["relative"])<1.e-10,
              ("verification row",tag,phase,i))
    for row,(tag,t) in zip(proof["restart"],((tag,t) for tag in RESTORE for t in (6,7)),strict=True):
        check(row["tag"]==tag and row["t"]==t and row["steps"]==count(jobs[tag],t+1)
              and hash_text(row["state"]) and hash_text(row["ledger"]), ("gate restart",tag,t))
    for row,name in zip(proof["stress"],("jh","flux"),strict=True):
        check(row["method"]==name and 0<=row["relative"]<1.e-10
              and type(row["projections"]) is int and 0<row["projections"]<=12,
              ("synthetic guard",name))
    device = proof["hardware"]
    check(device["precision"]==hardware["precision"]=="float64/complex128" and
          device["shared"] is True and device["device"]==hardware["device"], "gate device")
    return dict(checked=len(cases), max_relative=max(float(r["relative"]) for r in rows_),
                pressure=proof["stress"], pressure_both_six=all(r["projections"]==6 for r in proof["stress"]),
                restarts=len(proof["restart"]), probe_inputs=IDs, same_metadata=device==hardware)


def verify_sources(cfg, spec, parent_pin, pin):
    check(LOCK.is_file() and digest(LOCK)==pin and digest(PARENT)==parent_pin==cfg["parent"],
          "wrong lock or parent fingerprint")
    deps = dict(CODE)
    deps["feedback/locked/next50.json"] = pin
    deps["cascade/locked/next50.json"] = parent_pin
    for key in ("proof.json","checks.csv"):
        deps["feedback/validation/"+key] = digest(ROOT/"validation"/key)
    for f,h in deps.items():
        check(spec["code"].get("../"+f)==h, ("unstamped feedback source",f))
    proof = load(ROOT/"validation/proof.json")
    check(proof["model"]=={k:CODE["feedback/"+k] for k in PROOF} and proof["parent"]==parent_pin
          and proof["fit"]==digest(c.ROOT/"fit/calibration.json")
          and proof["checks"]==deps["feedback/validation/checks.csv"], "gate provenance")
    return proof


def verify_registration(work, spec, cfg, jobs, pin, parent_pin):
    proof = verify_sources(cfg,spec,parent_pin,pin)
    prior = load(PARENT)
    check(prev.canonical(roster(prior,parent_pin))==prev.canonical(cfg)==prev.canonical(spec["config"]),
          "feedback configuration differs from registered design")
    train = cert.training(work/"kf/dev-first")
    # The child includes all frozen parent code. Reconstruct that parent's
    # development choice and roster, without reading parent predictions or scores.
    verified = cert.registration(dict(spec,config=prior),prior,train)
    report = gate(jobs, rows(ROOT/"validation/checks.csv"), proof, train, spec["hardware"])
    return dict(cascade=verified, parent=parent_pin, gate=report,
                verification_sha256=digest(ROOT/"validation/proof.json")),train["first"]
