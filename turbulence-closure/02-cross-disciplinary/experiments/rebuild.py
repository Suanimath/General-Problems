"""Rebuild score tables from committed numerical artifacts, offline and without GPUs.

No DNS, device, temporary simulation cache or write access to the checkout required.
Use --available during a partial campaign. Existing score files are never overwritten.
"""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
FIRST=("steady64","steady32","wide64","wide32","stress64","stress32","margin64")
SECOND=("pressure","late","revisit")
TABLES=("scores","cost","pairs","survival","means","pooled")
ENV={**os.environ,"CUDA_VISIBLE_DEVICES":"","OMP_NUM_THREADS":"1",
     "OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1"}


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def values_close(a,b):
    if a==b:
        return True
    try:
        u,v=float(a),float(b)
    except ValueError:
        return False
    return math.isclose(u,v,rel_tol=2.e-12,abs_tol=5.e-14)


def check(a,b,strict):
    if sha(a)==sha(b):
        return 1
    if not strict and a.suffix==".csv":
        with a.open() as r,b.open() as s:
            for i,(x,y) in enumerate(zip(csv.reader(r),csv.reader(s),strict=True)):
                if not all(values_close(p,q) for p,q in zip(x,y,strict=True)):
                    raise ArithmeticError((a,i+1,"changed row"))
        return 0
    raise ArithmeticError((a,b,"changed artifact"))


def run(where,script,*args):
    cmd=[sys.executable,"-B",script,*map(str,args)]
    result=subprocess.run(cmd,cwd=HERE/where,env=ENV,stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,text=True)
    if result.returncode:
        sys.stderr.write(result.stdout[-3000:])
        raise RuntimeError((where,script,result.returncode))


def main(available=False,strict=False):
    count=exact=0
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp)
        def copy(where,files):
            path=HERE/where
            p=tmp/where
            shutil.copytree(path,p)
            for f in files:
                (p/f).unlink()
            return p
        def compare(where,dst,files):
            nonlocal count,exact
            n=sum(check(HERE/where/name,dst/name,strict) for name in files)
            count+=len(files)
            exact+=n
            print(where,len(files),"checked",n,"byte exact",flush=True)

        dest=tmp/"maps"
        dest.mkdir()
        run("public_dns","summarize.py","data/test",dest)
        compare("public_dns/tables/test",dest,
                ["summary.csv","paired.csv","intervals.csv","guards.csv"])
        dest=tmp/"audit"
        dest.mkdir()
        run("rollout","-c","from pathlib import Path; import sys,audit_holdout as a; "
                "a.REPORT=Path(sys.argv[1]);a.main(False,False); import stress; "
                "[a.save(k,v) for k,v in zip(('robust_frames','robust_summary','time_means'),"
                "stress.build(),strict=True)]",dest)
        compare("rollout/holdout/tables",dest,
                sorted(p.name for p in (HERE/"rollout/holdout/tables").glob("*.csv"))+["runtime.json"])
        jobs=[
            ("long_run","summarize_long.py","attempts failure_counts history means shells initial_spread"),
            ("symmetry","summarize_symmetry.py","shift_summary forecast"),
            ("fused","score_archive.py","summary paired"),
            ("harmonic","evaluate.py","summary gains acceleration"),
            ("multirate","audit.py","summary"),
            ("kf256","score_short.py","short_pairs short_summary short_budget single_pairs single_summary")]
        for where,script,fields in jobs:
            source=Path(where)/"data"
            files=[f+".csv" for f in fields.split()]
            dest=copy(source,files)
            run(where,script,dest)
            compare(source,dest,files)
        result=json.loads((HERE/"kf256/independent/crosscheck.json").read_text())
        for f,h in result["mainline"].items():
            if sha(HERE/"kf256/data"/f)!=h:
                raise ValueError(("short audit",f))
        for kind,names in (("climate",FIRST),("sweep",SECOND)):
            for key in names:
                source=Path(kind)/"results"/key
                if not (HERE/source/"statistics.sha256").is_file():
                    if available or kind=="sweep" and not (HERE/kind/"locked"/(key+".json")).exists():
                        continue
                    raise FileNotFoundError(source)
                files=[s+".csv" for s in (*TABLES,"bands")]
                if kind=="climate":
                    files.append("clock_blocks.csv")
                dest=copy(source,files)
                if kind=="climate":
                    for p,h in json.loads((dest/"run.json").read_text())["code"].items():
                        if sha(HERE/kind/"cuda"/p)!=h:
                            raise ValueError(("forecast source",p))
                    run(kind,"score.py",dest.parent,"--keys",key)
                    run(kind,"diagnose.py",dest.parent,"--keys",key)
                    run(kind,"reconcile.py",key,"--root",dest.parent,"--dst",tmp/"checks")
                    compare("climate/checks",tmp/"checks",[key+".json"])
                else:
                    run(kind,"assess_sweep.py",dest.parent,"--keys",key)
                compare(source,dest,files)
        if (HERE/"climate/results/steady64/statistics.sha256").is_file():
            run("climate","recovery/verify.py")
        for n in ("128","64","32"):
            key=Path("high_re/results")/n
            if not (HERE/key/"reference.json").is_file() and available:
                continue
            fields=["scores","means","pooled","pairs","cost","survival","monitor"]
            files=[s+".csv" for s in fields]
            dest=copy(key,files)
            run("high_re","score_re.py",dest.parent,"--sizes",n)
            compare(key,dest,files)
            if (HERE/key/"expanded.json").is_file() or not available:
                names=["expanded_"+s+".csv" for s in ("scores","means","pooled","pairs","blocks")]
                for name in names:
                    (dest/name).unlink()
                run("high_re","score_extended.py",dest.parent,"--sizes",n)
                compare(key,dest,names)
        for campaign in ("mosaic","mosaic2","mosaic3"):
            source=Path(campaign)/"results"
            if available and not (HERE/source/"audit.json").is_file():
                continue
            files=["metrics.json","audit.json",*(k+".csv" for k in
                     ("runs","grids","solver","matches","timing_repeats"))]
            dest=copy(source,files)
            if campaign=="mosaic":
                run(campaign,"ledger.py",dest)
            else:
                run(campaign,"run.py","tables",dest)
            compare(source,dest,files)
        for key in ("extended","whole","viscous"):
            source=Path("transport/results")/key
            if not (HERE/source/"statistics.sha256").is_file() and available:
                continue
            files=[k+".csv" for k in (*TABLES,"decision","amortized","frontier",
                          "block_pairs" if key=="viscous" else "bands")]
            dest=copy(source,files)
            run("transport","tally.py",dest.parent,"--keys",key)
            compare(source,dest,files)
        studies={"reserve":("reserve",),"deviator":("reserve",),"alternating":("reserve",),
                 "halo":("reserve",),
                 "match":("stationary","reserve","stationary64","reserve64"),
                 "cascade":("next50",),"li50":("next50",),"companions":("next50",),
                 "feedback":("next50",)}
        temporal=["transport/extended","transport/whole"]
        for kind,groups in studies.items():
            for key in groups:
                source=Path(kind)/"results"/key
                if kind=="match" and key.endswith("64") and not (HERE/kind/"locked"/(key+".json")).exists():
                    continue  # FP64 experiments are conditional on the prior throughput test.
                if not (HERE/source/"decision.csv").is_file() and available:
                    continue
                names=[*TABLES,"decision","amortized","frontier","bands"]
                if kind in ("match","li50","companions"):
                    names.extend(("effective","even","even_pairs"))
                if kind=="companions":
                    names.append("native")
                if kind=="halo":
                    names.append("memory")
                files=[n+".csv" for n in names]
                dest=copy(source,files)
                if kind=="match":
                    run(kind,"grade.py","--out",dest.parent,"--cases",key)
                elif kind=="companions":
                    run(kind,"judge.py","--out",dest.parent)
                else:
                    script={"reserve":"study.py","deviator":"experiment.py",
                            "alternating":"campaign_color.py","halo":"run_memory.py",
                            "cascade":"run_tail.py","li50":"paired50.py",
                            "feedback":"study_response.py"}[kind]
                    run(kind,script,"tables","--out",dest.parent)
                compare(source,dest,files)
                if kind not in ("companions","feedback"):
                    temporal.append(kind+"/"+key)
        for key in temporal:
            folder=HERE/"temporal/results"/key/"summary"
            if not (folder/"integrity.json").exists() and available:
                continue
            run("temporal","analyze.py","replay",key)
            print("temporal",key,"locked samples and three tables replayed",flush=True)
        for kind in ("climate","sweep","transport"):
            source=Path("reliability/tables")/kind
            if not (HERE/source/"dominance.csv").is_file() and available:
                continue
            dst=tmp/"reliability"
            run("reliability","joint.py",dst,"--programs",kind)
            compare(source,dst/kind,["dominance.csv","acceptance.csv","frontier.csv"])
    print("Total",count,"files checked",exact,"byte exact",flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--available",action="store_true",help="skip unfinished forecast groups")
    p.add_argument("--strict",action="store_true",help="require identical text including FP formatting")
    main(**vars(p.parse_args()))
