"""One-core synthetic test suite. The I/O guard rejects real inputs and archived scores."""
from __future__ import annotations
from contextlib import redirect_stdout
from dataclasses import replace
from functools import partial
from io import StringIO
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

LOCAL = Path(__file__).resolve().parent


def offline(event,args):
    if event.startswith("socket."):
        raise PermissionError(event)
    if event == "open" and isinstance(args[0], (str,Path)):
        path = Path(args[0]).resolve()
        if path.is_relative_to(LOCAL):
            return
        if path.is_relative_to(LOCAL.parents[1]) and path.suffix not in (".py",".pyc",".cu",".md",".sha256"):
            raise PermissionError(path)
        if path.suffix in (".npz",".raw",".npy",".csv",".pkl",".mat",".h5"):
            raise PermissionError(path)
        if path.is_relative_to(LOCAL.parents[1]) and args[1] and set("wa+")&set(args[1]):
            raise PermissionError(path)


if __name__ == "__main__":
    # shutil removes temporary fixtures with open(child_name, dir_fd=...).
    # The audit event omits dir_fd. Resolve these bare names inside the
    # fixture tree regardless of whether we start in li50/ or independent/.
    os.chdir(LOCAL)
    sys.addaudithook(offline)

import panel as p
import audit50 as audit
import contract50 as contract
import design
from panel import (TAGS, CASE, np, native, charge, schedule, steps, array_id, digest, rows, bind)
from observations import curl_normal
from reserve_fields import Physical
import test_match as fake
from test_match import write_csv, write_json, observations

SHA = "d"*64


def jobs():
    def make(t, source, k, mult, rate=1.):
        q = design.model(source,k,.145,rate)
        if t == "ladder_free":
            q["guard"] = False
        return design.entry(t,q,mult)
    entries = [p.LI, make("ladder","ladder",72,4),make("low_line","line",56,5),
               make("micro","line",56,2),make("low_jh","jh",64,4),
               make("low_ngm6","ngm6",24,10),make("ladder_free","ladder",72,4),
               make("twin_jh163","jh",72,4,1.63),make("twin_ngm6","ngm6",72,4),
               make("flux","flux",72,4),make("vector","line",144,2)]
    del entries[-1]["multiple"]
    plain = dict(tag="band",family="cn",model="band",k=48,pulse=0)
    entries.append(dict(tag="band",src="kf",main=None,early=None,baseline=plain,
                        compressed=False,channels=0))
    return {j["tag"]:j for j in entries}


def faces(w):
    """Forward sampling of a continuous velocity, independently of the curl check."""
    y = np.fft.fftfreq(64,1/64)[:,None]
    x = np.arange(33)[None,:]
    q = x*x+y*y
    r = w/np.where(q==0,1.,q)/p.filter_grid(64)
    def average(k,l):
        return np.sinc(l/64)*np.exp((2j*np.pi/64)*(k+l/2))
    f = np.stack([1j*y*r*average(x,y),-1j*x*r*average(y,x)],axis=1)
    return np.fft.irfft2(f,norm="forward").swapaxes(-1,-2).astype(np.float32)


def clean_observations(case,folder,cache,initial,ref,records):
    """All methods finish. Make LI more costly and less accurate without altering the time grid."""
    times = records["li"]
    trajectory = rows(folder/"tracks.csv")
    last = ref[0]
    for b,(left,n) in enumerate(case.blocks()):
        raw = (ref[left+1:left+n+1]*1.2).swapaxes(0,1).astype("<c8")
        w,delta = p.match_fields.canonical(case,raw,n)
        s,m = map(np.stack,zip(*(observations(v) for v in w),strict=True))
        o = np.zeros((case.count,24))
        o[:,4],o[:,6],o[:,8],o[:,11],o[:,12] = steps(p.LI,left+n),14.,1.,1.,delta
        checks = np.zeros((n,4))
        checks[:,2] = abs(w).max(axis=(1,2,3))
        path = cache/f"li-{b:03d}.npz"
        more = {} if b else dict(one=w[0])
        np.savez(path,li=raw,shells=s,moments=m,monitor=o,checks=checks,
                 over=(m[...,:2] > 100*initial[None,:,:2]).any(axis=2),
                 alive=np.ones((n,case.count),bool), **more)
        times[b].update(failed="0",exceedances="0",reduced=digest(path),
                        peak_sample=str(checks[:,2].max()), first=array_id(last), last=array_id(w[-1]),
                        forecast=array_id(np.concatenate((last[None],w))))
        last = w[-1]
    for t in trajectory:
        if t["tag"] == "li":
            t.update(steps_done=int(steps(p.LI,case.horizon)),failed_step=0,failed_time=None,
                     max_speed_squared=1.,roundoff=delta,peak=14.)
    write_csv(folder/"tracks.csv",trajectory)


def trial(path,case,healthy=False):
    cache_raw = {}
    side = 72

    def fields(c,folder,cache,archive):
        h = c.horizon
        rng = np.random.default_rng(1459)
        # Fixed trajectories with known amplitude scaling, never observations from the workspace.
        data = rng.normal(size=(c.count,h+1,side,side)).astype("<f4")*.07
        for i in c.ids:
            data[i] *= 1+.03*i
        grid = Physical(64)
        ref = np.stack([np.stack([grid.fingerprint_input(x) for x in member]) for member in data],axis=1)
        s,m = map(np.stack,zip(*(observations(v) for v in ref),strict=True))
        target = cache/"reference_inputs.npz"
        np.savez(target, initial=ref[0],first=ref[1],shells=s,moments=m)
        (folder/"reference_inputs.sha256").write_text(digest(target))
        ids = [dict(trajectory=i,raw=array_id(data[i,0]),input=array_id(ref[0,i])) for i in c.ids]
        run = dict(ids=ids,source=array_id(data),input=array_id(ref[0]))
        meta = dict(npy_sha256=run["source"], initial_sha256=[r["raw"] for r in ids],
                    trajectory_sha256=[array_id(v) for v in data],repeated_initial_pairs=[])
        cache_raw.update(run=run,meta=meta,ref=ref,raw=data)
        write_csv(folder/"reference.csv",[dict(trajectory=i,sha=array_id(data[i]),
                  max_field=0.,max_shell=0.,max_moment=0.) for i in c.ids])
        return run,ref,m[0]

    entrants = jobs()
    def contract_stub(root,c,entries,header):
        parent = dict(jobs=list(entries.values())[1:],choice=SHA)
        cfg = contract.configuration(c,parent,SHA,SHA)
        cache_raw["cfg"] = cfg
        header.update(config=cfg)
        return root/"fake.json"

    fixture = bind(fake.fixture, roster=jobs, fields=fields, make_contract=contract_stub,
                   schedule=schedule, advances=steps, charge=charge, CASES={case.name:case}, SEED=p.FIRST)
    folder,cache,_,_ = fixture(path,case)
    times = rows(folder/"times.csv")
    records = {t:[r for r in times if r["tag"] == t] for t in entrants}
    ref = cache_raw["ref"]
    if healthy:
        clean_observations(case,folder,cache,observations(ref[0])[1],ref,records)
    g = p.filter_grid(64)
    for t,j in entrants.items():
        if not p.is_raw(j):
            continue
        records[t][0]["first"] = array_id(p.times_real(p.times_real(ref[0],1/g),g))
        records[t][0]["k"] = str(p.frequency(j,0))
        records[t][0]["dt"] = str(case.interval/p.frequency(j,0))
    states = {}
    for k,(t,j) in enumerate(entrants.items()):
        records[t][0]["k"] = str(p.frequency(j,0))
        records[t][0]["dt"] = str(case.interval/p.frequency(j,0))
        for b in range(4,len(case.chunks()),4):
            row = records[t][b-1]
            tick = case.chunks()[b][0]
            dest = cache/f"{t}-{b//4%2}.npz"
            with np.load(cache/f"{t}-{b-1:03d}.npz",allow_pickle=False) as z:
                o = z["monitor"]
                if t == "li":
                    v,_ = p.match_fields.canonical(case,z["li"],case.chunks()[b-1][1])
                    np.savez(dest,velocities=faces(v[-1]),last=v[-1],frames=np.int32(tick),
                         steps=np.int32(steps(j,tick)),first_bad=o[:,5].astype(np.int32),
                         peak_speed2=o[:,11].astype(np.float32))
                else:
                    w = ref[tick]*(1.01 if t == "micro" else 1.05+.01*k)
                    if p.is_raw(j):
                        w = p.times_real(w,1/g)
                        row["last"] = array_id(p.times_real(w,g))
                        records[t][b]["first"] = row["last"]
                    plus = {"stress":np.zeros((3,*w.shape),complex)} if j["main"] else {}
                    np.savez(dest,completed=b,obs=o,w=w,acc=np.zeros_like(w),**plus)
            states[t] = digest(dest)
    b = 4*((len(case.chunks())-1)//4)
    write_json(cache/"resume.json",dict(b=b,t=case.chunks()[b][0],states=states,
               times=times[:b*len(entrants)]))
    write_csv(folder/"times.csv",times)
    write_csv(folder/"resume-4.csv",rows(folder/"setup.csv"))
    tracking = ("times.csv","tracks.csv","setup.csv","resume-4.csv","run.json")
    write_json(folder/"complete.json",dict(resumed=True,elapsed_s=310.,
               data={q:digest(folder/q) for q in tracking}))
    costs = {}
    for index,rel in enumerate(("fit/calibration_cost.csv","../cascade/fit/cost.csv")):
        f = path/"transport"/rel
        f.parent.mkdir(exist_ok=True,parents=True)
        write_csv(f,[dict(src="kf",n=64,units=21.+index,total_s=.3+index)])
        costs[rel] = digest(f)
    marker = p.load(folder/"complete.json")
    info = dict(compile_s=.4,restarts=contract.restarts(case,entrants,folder,marker))
    args = dict(case=case, folder=folder, cache=cache, run=cache_raw["run"],cfg=cache_raw["cfg"],
                jobs=entrants,code=costs,info=info,stream=list(enumerate(cache_raw["raw"])),
                meta=cache_raw["meta"],side=side,root=path)
    return args,ref


class Audit(unittest.TestCase):
    def test_calendar_budget_and_plans(self):
        entries = jobs()
        self.assertEqual(tuple(entries), TAGS)
        self.assertEqual(len(CASE.chunks()),51)
        self.assertEqual(len(CASE.even()),200)
        self.assertEqual([steps(p.LI,t) for t in (1,2,496,499)],[143,285,70680,71108])
        self.assertEqual(p.MAC*50*71108,3_707_602_521_292_800)
        self.assertAlmostEqual(curl_normal().max(),12.427915906502442)
        costs = {}
        for tag,j in entries.items():
            a,b = np.sum([charge(j,64,t,n) for t,n in CASE.blocks()],axis=0)*50
            costs[tag] = dict(fft_units=a,full_charge=b)
            self.assertGreaterEqual(b,a)
        graphs = p.graph_totals(CASE,entries,costs)
        self.assertEqual(graphs["totals"]["li"]["transforms_per_member"],427648)
        self.assertEqual(graphs["totals"]["ladder"]["calls"],72*(499+18)+18)
        self.assertEqual(graphs["totals"]["low_ngm6"]["rk4_starter_steps"],6)
        self.assertLess(costs["ladder"]["fft_units"],costs["li"]["fft_units"])
        self.assertGreater(costs["micro"]["full_charge"],costs["micro"]["fft_units"])
        self.assertAlmostEqual(costs["low_ngm6"]["fft_units"],50*10*(24*(499+54)+18))
        self.assertEqual(set(graphs["cost_by_prefix"]), set(entries)-{"li"})

    def test_all_rate_changes(self):
        for j in jobs().values():
            k, pulse = schedule(j)
            first = p.frequency(j,0)
            if pulse:
                self.assertEqual(steps(j,6),6*first)
                self.assertAlmostEqual(p.instant(CASE,j,6*first-1),CASE.interval*(6-1/first))
                self.assertAlmostEqual(p.instant(CASE,j,6*first+1),CASE.interval*(6+1/k))
            if j["tag"] == "li":
                t = np.arange(1,500)
                before = 142*t + t//2
                np.testing.assert_array_equal(steps(j,t),before+t%2)
                self.assertGreater(p.instant(CASE,j,71108),499*CASE.interval)

    def test_full_clock_receipt_without_fields(self):
        """Generate all 612 clocks and 600 rows from explicit formulas and restart lengths."""
        roster = jobs()
        ids = [dict(trajectory=i,raw=f"{i+100:064x}",input=f"{i+200:064x}") for i in range(50)]
        timers,setup,states = {},[],[]
        for name,j in roster.items():
            li = name == "li"
            main = j["main"]
            rate = 142.5 if li else main["k"] if main else 48
            prefix = main and j["early"]
            start = prefix["k"] if prefix else rate
            def step(t):
                return ((285*t+1)//2 if li else start*min(t,6)+rate*max(t-6,0))
            failed = np.zeros(50,int)
            if name == "low_ngm6":
                failed[:3] = [6*start-1,6*start,6*start+1]
            units = 0.
            for block,(left,n) in enumerate([(0,6)]+[(x,10) for x in range(6,496,10)]+[(496,3)]):
                end = left+n
                k = start if left == 0 else rate
                budget = step(end)-step(left)
                if li:
                    cost = full = (6*budget+2*n+2*(left==0))*4/9*math.log(64)/math.log(96)
                elif main:
                    extra = left in (0,6)
                    gate = budget//4+12*extra if main["method"] == "line" else 0
                    base = (budget+9*extra)*j["channels"]
                    cost,full = base+gate*(2+1/24),base+gate*4
                else:
                    cost = full = 55*budget*(100/96)**2*math.log(100)/math.log(96)
                move = .01 if main and left == 6 else 0.
                units += 50*cost
                timers[block,name] = dict(tag=name,block=block,start=left,frames=n,batch=50,
                      steps_done=step(end),failed=int(np.count_nonzero((failed>0)&(failed<=step(end)))),
                      k=k,dt=CASE.interval/k,exceedances=0,projects=0,device_s=1.,wall_s=1.1,
                      transfer_s=move,transfer_device_s=.8*move,fft_units=50*cost,full_charge=50*full,
                      first=SHA,last=SHA,reduced=SHA,forecast=SHA)
            setup.append(dict(tag=name,k=rate,pulse=6 if main else 0,steps=step(499),fft_units=units,
                         setup_s=1.5,compile_s=.25 if li else None,buffer_bytes=None if li else 512))
            for i,f in enumerate(failed):
                time = CASE.interval*(f/start if f<=6*start else 6+(f-6*start)/rate) if f else None
                states.append(dict(tag=name,**ids[i],failed_step=f,steps_done=f or step(499),
                        failed_time=time,peak_is_bound=li,peak=14 if li else 7.,capped=0,gap=0.,
                        rescales=0,min_factor=1.,requests=(1 if name=="ladder_free" else 0) if main else None,
                        max_correction=0. if main else None,attempts=None,largest_excess=None,
                        max_speed_squared=1. if li else None,roundoff=0. if li else None))
        times = []
        for b in range(51):
            sequence = np.random.Generator(np.random.PCG64(2026126650+b)).permutation(12)
            times.extend(dict(timers[b,TAGS[i]],slot=s) for s,i in enumerate(sequence))
        with TemporaryDirectory(dir=LOCAL) as name:
            loc = Path(name)
            for f,a in (("setup",setup),("tracks",states),("times",times)):
                write_csv(loc/(f+".csv"),a)
            _,clocks,bad,cost = p.ledger(CASE,loc,dict(ids=ids),roster)
            self.assertEqual(len(states),600)
            self.assertEqual(len(times),612)
            self.assertEqual(cost["li"]["steps"],71108)
            self.assertEqual(bad["low_ngm6"][:3].tolist(),[1439,1440,1441])
            self.assertEqual([r["failed"] for r in clocks["low_ngm6"][:2]],["2","3"])

    def test_decision(self):
        r = dict(within=True,common=43,candidate_failed=0,base_failed=7,
                 exact_two_sided=2/2**7,low975=.007)
        self.assertTrue(audit.decision(r)["joint"])
        for q in (dict(within=False),dict(common=0,low975=None),dict(low975=0.),
                  dict(base_failed=0),dict(exact_two_sided=.025),dict(candidate_failed=1)):
            self.assertFalse(audit.decision(r|q)["joint"])

    def test_complete_fixture(self):
        c = replace(CASE,horizon=79,burn=9,count=4)
        with TemporaryDirectory(dir=LOCAL) as name:
            args,ref = trial(Path(name),c)
            report,data,tables = audit.recalculate(**args)
            self.assertEqual(report["li_native_events"][0]["native_step"],143)
            self.assertEqual(report["draws"],50000)
            self.assertEqual(report["full_vs_li"]["common"],2)
            self.assertEqual(report["full_vs_li"]["exact_two_sided"],.5)
            self.assertFalse(report["formal"]["joint"])
            self.assertEqual(data["li"]["first_over"].tolist(),[0,0,3,0])
            self.assertEqual(report["native_and_effective"]["li"]["effective_failed"],2)
            self.assertTrue(np.isnan(data["li"]["even"][[1,2]]).all())
            self.assertEqual(report["checkpoints"]["checked_prefix"],8*12)
            self.assertEqual(list(report["checkpoints"]["generations"]),["8","4"])
            self.assertEqual(report["observations"]["public"]["raw_frames"],320)
            self.assertAlmostEqual(report["cold_primary"]["seconds"],
                                   report["methods"]["ladder"]["job_s"]+1.7)
            self.assertAlmostEqual(report["methods"]["ladder"]["log_E"],2*math.log(1.06))
            self.assertEqual(len(tables["even_pairs"]),396)
            self.assertEqual(len(tables["amortized"]),121)
            self.assertEqual(len(tables["survival"]),132)
            li = [r for r in tables["effective"] if r["tag"] == "li"]
            self.assertEqual((li[2]["failed_step"],li[2]["native_step"]),(428,999))
            folder = args["folder"]
            ref_rows = rows(folder/"reference.csv")
            fake.publish_fixture(folder,data,tables,report["native_and_effective"]["li"]["worst_roundoff"])
            write_csv(folder/"reference.csv",ref_rows)
            contract.seal(folder)
            verdict = audit.compare(folder,report,data,tables)
            self.assertEqual(verdict["mismatches"],0,verdict["examples"])
            self.assertEqual(verdict["status"],"review_native")
            json.dumps(verdict,allow_nan=False,default=lambda x:x.item())
            # A score edit must be caught even if no raw record was changed.
            change = rows(folder/"decision.csv")
            change[0]["common"] = 4
            write_csv(folder/"decision.csv",change)
            self.assertEqual(audit.compare(folder,report,data,tables)["mismatches"],1)
            # Corrupting a state must fail even when no resume occurred on that slot.
            active = args["cache"]/"li-0.npz"
            with active.open("ab") as out:
                out.write(b"altered")
            with self.assertRaisesRegex(ValueError,"checkpoint checksum"):
                audit.recalculate(**args,reps=37)

    def test_clock_damage(self):
        c = replace(CASE,horizon=39,burn=9,count=4)
        with TemporaryDirectory(dir=LOCAL) as name:
            args,ref = trial(Path(name),c)
            folder = args["folder"]
            entries = args["jobs"]
            run = args["run"]
            original = rows(folder/"times.csv")
            p.ledger(c,folder,run,entries)
            for key in ("slot","fft_units","steps_done","k","transfer_s","dt"):
                a = original[0][key]
                original[0][key] = 1+float(a)
                write_csv(folder/"times.csv",original)
                with self.assertRaises(ValueError):
                    p.ledger(c,folder,run,entries)
                original[0][key] = a
            write_csv(folder/"times.csv",original)
            p.ledger(c,folder,run,entries)
            damaged = args["cache"]/"li-000.npz"
            with damaged.open("ab") as out:
                out.write(b"altered")
            with self.assertRaisesRegex(ValueError,"block file"):
                audit.recalculate(**args,reps=13)

    def test_healthy_command_line(self):
        c = replace(CASE,horizon=39,burn=9,count=4)
        with TemporaryDirectory(dir=LOCAL) as name:
            root = Path(name)
            args,_ = trial(root,c,healthy=True)
            checked = [args[k] for k in ("run","cfg","jobs","info","code")]
            result,data,tables = audit.recalculate(**args,reps=111)
            self.assertTrue(result["formal"]["accuracy"])
            self.assertFalse(result["formal"]["stability"])
            self.assertFalse(result["formal"]["joint"])
            self.assertEqual(result["full_vs_li"]["exact_two_sided"],1.)
            self.assertEqual(result["full_vs_li"]["common"],4)
            self.assertEqual(result["full_vs_li"]["better"],4)
            self.assertAlmostEqual(result["failure_upper95"]["li"]["one_sided"],1-.05**.25)
            self.assertEqual(result["li_native_events"],[])
            folder = args["folder"]
            ref_rows = rows(folder/"reference.csv")
            fake.publish_fixture(folder,data,tables,result["native_and_effective"]["li"]["worst_roundoff"])
            write_csv(folder/"reference.csv",ref_rows)
            args["cache"].rename(root/c.name)
            target = root/"report.json"
            argv = ["audit50.py","--pinned",SHA,"--parent",SHA,"--out",target,
                    "--folder",folder,"--spool",root,"--work",root,"--starts",root,"--cache",root]
            rerun = partial(audit.recalculate,root=root,reps=111,side=72)
            with (patch.object(audit,"CASE",c),patch.object(audit,"inspect",return_value=checked),
                  patch.object(audit.tail,"opened",return_value=(args["stream"],args["meta"])),
                  patch.object(audit,"recalculate",rerun),
                  patch.object(sys,"argv",list(map(str,argv))),redirect_stdout(StringIO())):
                audit.main()
            record = p.load(target)
            self.assertEqual(record["status"],"ok")
            self.assertEqual(len(record["checked_rows"]),14)
            self.assertEqual(record["mismatches"],0)
            self.assertFalse(record["formal"]["joint"])

    def test_gate_and_hash_lock(self):
        with TemporaryDirectory(dir=LOCAL) as name:
            root = Path(name)
            lock = root/"new.json"
            parent = root/"earlier.json"
            write_json(lock,{})
            write_json(parent,{"choice":SHA})
            with patch.object(contract,"LOCK",lock),patch.object(contract,"PARENT",parent):
                for pins in ((SHA,digest(parent)),(digest(lock),SHA)):
                    with self.assertRaisesRegex(ValueError,"predeclared"):
                        contract.inspect(root,root,root,*pins)
            gpu = dict(conv=7,fft=3,ifft=3,graph_mac=p.MAC,bits=32,jax="0.10.0",backend="gpu",
                       precision="highest",compiled=SHA,lowered=SHA,field=SHA,restart=True,
                       steps=285,model=p.LI_SHA,peak=.25,bound=7.)
            cpu = dict(gpu,backend="cpu")
            rows_li = [dict(t=i,steps=k,wall_s=.02,device_s=.01,max_roundoff=.00001,
                            field=SHA,transfer_s=0.,transfer_device_s=0.)
                       for i,k in enumerate((143,285,428),1)]
            pilot = dict(info=gpu,setup=dict(compile_s=1.,setup_s=2.),batch=50,probes=rows_li)
            hw = dict(capacity=12,driver=13000,cuda=13000,cufft=12001,device="4500",
                      cupy="14",numpy="2",python="3",shared=True)
            cpu_path = root/"match/validation/cpu32.json"
            write_json(cpu_path,cpu)
            opts = jobs()
            probes = []
            for t in TAGS[1:]:
                j = opts[t]
                plan = [j["early"],j["main"]] if j["main"] else [{"method":"band","k":48}]
                for m in plan:
                    for i in (0,1):
                        probes.append(dict(tag=t,solver=m["method"],k=m["k"],member=i,
                                  steps=12 if j["main"] else 48,input=str(i)*64,relative=1.e-14))
            path = root/"li50/validation/spectral.csv"
            path.parent.mkdir(parents=True)
            write_csv(path,probes)
            proof = dict(gpu,probe=pilot,cases=42,solver=digest(path),input=digest(cpu_path),
                         batch=50,parent=SHA,relative=[.00001,.000012],device_info=hw,baseline_binary=SHA)
            run = dict(li=gpu,hardware=dict(hw,precision=dict(li="float32",spectral="float64")))
            with patch.object(contract,"ROOT",root/"li50"),patch.object(contract,"EXP",root):
                self.assertEqual(contract.gates(CASE,opts,SHA,run,proof,cpu)["cases"],42)
                for edits in (dict(relative=[0.,.001]),dict(precision="default"),dict(restart=False),
                              dict(batch=30),dict(solver=SHA),dict(parent="1"*64),dict(cases=40)):
                    with self.assertRaises(ValueError):
                        contract.gates(CASE,opts,SHA,run,proof|edits,cpu)

    def test_external_weight_parser_with_synthetic_bytes(self):
        # Make inert byte fragments, without pickle or any real tensor values.
        total = bytearray(1_023_279)
        offset = 362
        metadata = []
        for layer,m in enumerate([64]*6+[120]):
            incoming = 2 if layer == 0 else 64
            for i,shape in enumerate(([m],[3,3,incoming,m])):
                payload = np.full(shape,layer+i,dtype="<f4").tobytes()
                metadata.append(dict(dtype="<f4",shape=shape,
                                     sha256=contract.sha256(payload).hexdigest()))
                total[offset:offset+5+len(payload)] = b"B"+len(payload).to_bytes(4,"little")+payload
                # The first layer and generic layers have distinct header lengths.
                offset += len(payload)+(54 if layer == i == 0 else 48 if i == 0 else 160)
            if layer < 6:
                # Array boundaries anchored independently by the following layer's bias.
                offset = 5440 + 147920*layer
        total[1022160:1022170] = bytes((67,8))+np.float64(p.LI_DT).tobytes()
        with TemporaryDirectory(dir=LOCAL) as name:
            root = Path(name)
            (root/"learned").mkdir()
            f = root/"learned/LI_ckpt.pkl"
            f.write_bytes(total)
            with patch.object(contract,"LI_SHA",digest(f)):
                good = contract.learned(root,metadata)
                self.assertEqual(good["kernel_weights"]*64**2,p.MAC)
                self.assertEqual(good["scalars"]-good["kernel_weights"],504)
                false = [dict(r) for r in metadata]
                false[-1]["sha256"] = "0"*64
                with self.assertRaisesRegex(ValueError,"learned parameter"):
                    contract.learned(root,false)
                total[1022162] ^= 1
                f.write_bytes(total)
                with self.assertRaisesRegex(ValueError,"wrong external"):
                    contract.learned(root,metadata)
            with patch.object(contract,"LI_SHA",digest(f)),self.assertRaisesRegex(ValueError,"model step"):
                contract.learned(root,metadata)


if __name__ == "__main__":
    unittest.main()
