"""Single-CPU audit tests. Only generated data below this file's directory are permitted."""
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
    if event.startswith("socket.") or (event=="import" and args[0].split(".")[0] in ("jax","cupy")):
        raise PermissionError(event)
    if event=="open" and isinstance(args[0],(str,Path)):
        path = Path(args[0]).resolve()
        if path.is_relative_to(LOCAL):
            return
        if path.is_relative_to(LOCAL.parents[1]) and path.suffix not in (".py",".pyc",".cu",".md",".sha256"):
            raise PermissionError(path)
        if path.suffix in (".npz",".raw",".npy",".csv",".pkl",".mat",".h5"):
            raise PermissionError(path)
        if path.is_relative_to(LOCAL.parents[1]) and args[1] and set("wa+")&set(args[1]):
            raise PermissionError(path)


if __name__=="__main__":
    os.chdir(LOCAL)
    sys.addaudithook(offline)

import audit
import invoice as p
import signals
import provenance as prov
from invoice import CASE, NET, TAGS, PRICE, np, digest, load, rows, array_id, check
sys.path.insert(0,str(p.li.HERE))
import selftest as old
check(Path(old.__file__).resolve()==p.li.HERE/"selftest.py", "fixture module collision")
from test_match import write_json, write_csv
SHA = "d"*64


def clock_tables(folder,case,run,jobs,times,states,setup,cache=None):
    order = []
    for b,_ in enumerate(case.blocks()):
        rng = np.random.Generator(np.random.PCG64(2026122712+b))
        order.extend(dict(times[TAGS[i]][b],slot=s) for s,i in enumerate(rng.permutation(9)))
    indexed = [v for r in order[-9:] for v in states if v["tag"]==r["tag"]]
    for name,items in (("times",order),("tracks",indexed),("setup",setup)):
        write_csv(folder/(name+".csv"),items)
    if cache is not None:
        b = (len(case.chunks())-1)//4*4
        receipts = {k:digest(cache/f"{k}-{b//4%2}.npz") for k in jobs}
        write_json(cache/"resume.json",dict(b=b,t=case.chunks()[b][0],states=receipts,
                   times=order[:b*9]))
        write_csv(folder/"resume-4.csv",setup)
        write_json(folder/"run.json",run)
        write_json(folder/"complete.json",dict(resumed=True,elapsed_s=234.,
                   data={f:digest(folder/f) for f in ("times.csv","setup.csv","tracks.csv",
                                                       "run.json","resume-4.csv")}))


def fixture(root,healthy=False):
    case = replace(CASE,horizon=39 if healthy else 79,burn=9,count=4)
    args,ref = old.trial(root,case,healthy=healthy)
    cfg = p.configuration(case,args["cfg"],SHA)
    jobs = {r["tag"]:r for r in cfg["jobs"]}
    folder,cache = args["folder"],args["cache"]
    timings,tracks,setup = [rows(folder/(x+".csv")) for x in ("times","tracks","setup")]
    clocks,states,init = {},[],[]
    for tag,j in jobs.items():
        name = "li" if tag in NET else tag
        timeline = [dict(r,tag=tag,extra_batches=0,measured_fft=r["fft_units"])
                    for r in timings if r["tag"]==name]
        origin, = [dict(r,tag=tag) for r in setup if r["tag"]==name]
        people = [dict(r,tag=tag,checked_steps=None,nonfinite=None,extra_batches=0)
                  for r in tracks if r["tag"]==name]
        if tag in NET:
            last = ref[0]
            previous = 0
            for b,(t,n) in enumerate(case.blocks()):
                with np.load(cache/f"li-{b:03d}.npz",allow_pickle=False) as src:
                    x = {q:src[q] for q in src.files}
                raw,o = x.pop("li"),x["monitor"]
                if not healthy and tag=="epd":  # No common survivors, failed first bracket.
                    raw[:] = 0
                    x["over"][:] = x["alive"][:] = False
                    x["moments"][:] = x["shells"][:] = np.nan
                    x["checks"][:] = 0.
                    o[:] = 0.
                    o[:,4:6],o[:,6],o[:,8] = 143,1.e120,1.
                fixed,delta = signals.canonical(case,raw,n)
                if not b:
                    x["one"] = fixed[0]
                uv = np.stack([old.faces(frame) for frame in fixed])
                vel = signals.face_trace(uv.reshape(-1,2,64,64)).reshape(n,case.count,4)
                x.update(trace=vel.astype("f4"),raw=raw)
                dead = o[:,5]!=0
                large = o[:,5]==999
                count = int(large.any())
                o[:,11],o[:,12] = np.where(large,2.e6,1.),delta
                o[:,13],o[:,14],o[:,15] = large,dead&~large,count
                path = cache/f"{tag}-{b:03d}.npz"
                np.savez(path,**x)
                if (b+1)%4==0 and b+1<len(case.chunks()):
                    np.savez(cache/f"{tag}-{(b+1)//4%2}.npz",last=fixed[-1],velocities=uv[-1],
                      frames=np.int32(t+n),steps=np.int32(p.steps(j,t+n)),first_bad=o[:,5].astype("i4"),
                      peak_speed2=o[:,11].astype("f4"),checks=o[:,13].astype("i4"),
                      peak_upper=np.where(dead,0.,o[:,6]).astype("f4"),invalid_speed=o[:,14].astype("i4"),
                      extra_batches=np.int32(count))
                units = case.count*p.charge(j,64,t,n)[0]
                timeline[b].update(first=array_id(last),last=array_id(fixed[-1]),
                       forecast=array_id(np.concatenate((last[None],fixed))),reduced=digest(path),
                       failed=int(dead.sum()),exceedances=int(x["over"].sum()),
                       peak_sample=x["checks"][:,2].max(),fft_units=units,full_charge=units,
                       extra_batches=count,measured_fft=units+2*case.count*PRICE*(count-previous))
                last,previous = fixed[-1],count
            origin.update(fft_units=sum(r["fft_units"] for r in timeline))
            for i,r in enumerate(people):
                f = int(o[i,5])
                r.update(failed_step=f,steps_done=int(o[i,4]),peak=o[i,6],roundoff=o[i,12],
                         max_speed_squared=o[i,11],failed_time=f*p.LI_DT if f else None,
                         checked_steps=int(o[i,13]),nonfinite=int(o[i,14]),extra_batches=count)
        clocks[tag] = timeline
        init.append(origin)
        states.extend(people)
    args["run"].update(config=cfg)
    clock_tables(folder,case,args["run"],jobs,clocks,states,init,cache)
    info = dict(compile_s=.4,restarts=p.restarts(case,jobs,folder,load(folder/"complete.json")))
    return dict(args,cfg=cfg,jobs=jobs,info=info)


def publish(folder,data,tables):
    for t,items in tables.items():
        if t!="reference":
            write_csv(folder/(t+".csv"),items)
    np.savez(folder/"statistics.npz",**{tag+"_"+k:v for tag,d in data.items() for k,v in d.items()})
    for name,ext in (("velocity","csv"),("statistics","npz")):
        (folder/(name+".sha256")).write_text(digest(folder/(name+"."+ext)))


class Tests(unittest.TestCase):
    def test_every_entrant_fails(self):
        with TemporaryDirectory(dir=LOCAL) as name:
            args = fixture(Path(name),healthy=True)
            case,jobs = args["case"],args["jobs"]
            _,data,_ = audit.recalculate(**args,reps=23)
            tracks,clock,_,costs = p.ledger(case,args["folder"],args["run"],jobs)
            ev = signals.Evaluation(jobs)
            ev.public_info = {}
            masks = {"public":np.zeros(case.count,bool)}
            for t,a in data.items():
                if t!="public":
                    masks[t] = np.ones(case.count,bool)
                    for k,field in a.items():
                        field[:] = 1 if k=="first_over" else np.nan
                    for r in tracks[t]:
                        r.update(failed_step="1",failed_time="1.")
                ev.data[t] = a
                ev.even[t] = dict(even=a["even"])
            _,tables = ev.compare(case,jobs,args["cfg"],data,masks,tracks,costs,clock,23)
            self.assertEqual(tables["pairs"],[])
            self.assertTrue(all(a["common"]==0 and a["both_failed"]==4 for a in tables["survival"]))
            self.assertTrue(all(q["n_pairs"]==0 for q in tables["even_pairs"]))
            self.assertTrue(all(r["low975"] is None and not r["meets_joint"] for r in tables["decision"]))

    def test_private_preflight(self):
        hw = dict(shared=True,device="synthetic 4500",capacity=1,driver=1,cuda=13010,cufft=12011,
                  cupy="dry",numpy="dry",python="dry",precision=dict(lc="float32",epd="float32",spectral="float64"))
        names = ("objects.py","bindings.py","manifest.json","native.py","calibrate.py","REGISTER.md")
        delta = dict(relative=1.e-7,rows=[dict(t=t,diagnostics=flag,sha=SHA,hit=0,wall_s=.02,
               device_s=.01,transfer_s=0.,transfer_device_s=0.)
               for t in (1,2,3) for flag in (bool(t%2),not t%2)])
        cpu,run = {},dict(hardware=hw,networks={})
        gpu = dict(batch=50,step=p.LI_DT,gpu=hw,checks={},overhead={t:delta for t in NET},
                   inputs={k:prov.CONTRACT["companions/"+k] for k in names})
        host = dict(backend=dict(backend="cpu",bits=32,precision="highest",jax="0.10.0"),
                    observations={},samples=prov.SAMPLES,oracle=prov.CONTRACT["companions/independent/oracle.py"])
        device = dict(host,backend=dict(host["backend"],backend="gpu"))
        for t in NET:
            graph = dict(conv=p.CONV[t],fft=p.FFT[t]//2,ifft=p.FFT[t]//2,graph_mac=p.MAC[t],lowered=SHA,compiled=SHA)
            run["networks"][t] = dict(graph,**device["backend"])
            trial = dict(graph,output=SHA,steps=285,raw=p.HASH[t],speed=1.,peak=14.,restart=True,sample=[[1.]*4]*2)
            cpu[t] = dict(trial,**host["backend"],agreement=1.e-7)
            gpu["checks"][t] = dict(trial,**device["backend"],consistency=[1.e-7]*2)
            host["observations"][t] = dict(graph=graph,ref=SHA,output=SHA,relative=[1.e-7]*4,
                  increment_relative=[1.e-6]*4,diagnostics=[[1.]*4]*4)
        with TemporaryDirectory(dir=LOCAL) as name, patch.object(prov,"ROOT",Path(name)):
            path = Path(name)/"validation"
            write_json(path/"cpu32.json",cpu)
            gpu.update(cpu=digest(path/"cpu32.json"))
            for key,rec in zip(prov.PROOFS[1:],(gpu,host,device),strict=True):
                write_json(path/key,rec)
            result = prov.proofs(CASE,run,{})
            self.assertEqual(result["networks"]["lc"]["short_diagnostic_ratio"]["device_s"],1.)
            gpu["checks"]["epd"]["conv"] = 14
            write_json(path/"gpu32.json",gpu)
            with self.assertRaisesRegex(ValueError,"JAX graph"):
                prov.proofs(CASE,run,{})

    def test_full_clock(self):
        cfg = p.configuration(CASE,dict(jobs=list(old.jobs().values())),SHA)
        jobs = {q["tag"]:q for q in cfg["jobs"]}
        ids = [dict(trajectory=i,raw=f"{i+1:064x}",input=f"{100+i:064x}") for i in range(50)]
        tracks,setup,timers = [],[],{}
        for tag,j in jobs.items():
            net,main = tag in NET,j["main"]
            rate = 142.5 if net else main["k"] if main else 48
            start = j["early"]["k"] if main else rate
            total,units = 0,0.
            timers[tag] = []
            for b,(left,n) in enumerate([(0,6)]+[(x,10) for x in range(6,496,10)]+[(496,3)]):
                k = rate if b else start
                count = math.ceil(k*n)
                total += count
                if net:
                    cost = full = (2*n+2*(not b)+6*count*(tag=="lc"))*4/9*math.log(64)/math.log(96)
                elif main:
                    gate = count//4+12*(b<2) if main["method"]=="line" else 0
                    base = (count+9*(b<2))*(10 if tag=="low_ngm6" else 4)
                    cost,full = base+gate*(2+1/24),base+gate*4
                else:
                    cost = full = 55*count*(100/96)**2*math.log(100)/math.log(96)
                move = .01 if main and b==1 else 0.
                units += cost*50
                timers[tag].append(dict(tag=tag,block=b,start=left,frames=n,batch=50,k=k,
                     steps_done=total,failed=0,dt=CASE.interval/k,exceedances=0,projects=0,
                     device_s=1.,wall_s=1.1,transfer_s=move,transfer_device_s=.8*move,
                     fft_units=cost*50,full_charge=full*50,extra_batches=0,measured_fft=cost*50,
                     first=SHA,last=SHA,reduced=SHA,forecast=SHA))
            setup.append(dict(tag=tag,k=rate,pulse=6 if main else 0,steps=total,fft_units=units,
                         setup_s=1.5,compile_s=.25 if net else None,buffer_bytes=None if net else 512))
            for item in ids:
                tracks.append(dict(tag=tag,**item,failed_step=0,steps_done=total,failed_time=None,
                    peak_is_bound=net,peak=14.,capped=0,gap=0.,rescales=0,min_factor=1.,
                    requests=0 if main else None,max_correction=0. if main else None,
                    attempts=None,largest_excess=None,max_speed_squared=1. if net else None,
                    roundoff=0. if net else None,checked_steps=0 if net else None,
                    nonfinite=0 if net else None,extra_batches=0))
        with TemporaryDirectory(dir=LOCAL) as name:
            d = Path(name)
            run = dict(ids=ids)
            clock_tables(d,CASE,run,jobs,timers,tracks,setup)
            src,clocks,_,costs = p.ledger(CASE,d,run,jobs)
            graph = p.graphs(CASE,jobs,costs,clocks)
            self.assertEqual(sum(map(len,src.values())),450)
            self.assertEqual(sum(map(len,clocks.values())),459)
            for tag,number in zip(NET,[427648,1000]):
                self.assertEqual(graph["totals"][tag]["lower_per_member"],number)
                self.assertEqual(costs[tag]["steps"],71108)
            self.assertEqual(costs["ladder"]["steps"],72*(499+18))
            self.assertLess(costs["epd"]["fft_units"],costs["ladder"]["fft_units"])
            self.assertLess(costs["ladder"]["fft_units"],costs["lc"]["fft_units"])
            for delta in (dict(extra_batches=2),dict(device_s=-1),dict(slot=5),dict(full_charge=1.)):
                clock = rows(d/"times.csv")
                clock[0].update(delta)
                write_csv(d/"times.csv",clock)
                with self.assertRaises(ValueError):
                    p.ledger(CASE,d,run,jobs)
                clock_tables(d,CASE,run,jobs,timers,tracks,setup)

    def test_numerical_whitelist(self):
        from hashlib import sha256
        for tag in NET:
            n,dt,offsets = prov.POSITIONS[tag]
            raw = bytearray(n)
            raw[dt:dt+2] = b"C\x08"
            raw[dt+2:dt+10] = np.float64(p.LI_DT).tobytes()
            raw[-8:-3] = b"J"+(500000).to_bytes(4,"little")
            info = []
            for shape,pair in zip(p.kernels(tag),offsets,strict=True):
                for suffix,at,dims in zip(("/b","/w"),pair,(shape[-1:],shape),strict=True):
                    data = np.zeros(dims,dtype="f4").tobytes()
                    w = 1 if len(data)<256 else 4
                    raw[at:at+1+w] = (b"C" if w==1 else b"B")+len(data).to_bytes(w,"little")
                    info.append(dict(name="synthetic"+suffix,shape=dims,dtype="<f4",
                                     sha256=sha256(data).hexdigest()))
            with self.assertRaisesRegex(ValueError,"external bytes"):
                prov.read_numeric(tag,raw,info)
            with patch.object(prov,"HASH",{tag:sha256(raw).hexdigest()}):
                record = prov.read_numeric(tag,raw,info)
                self.assertEqual(record["mac"],p.MAC[tag])
                info[-1]["sha256"] = SHA
                with self.assertRaisesRegex(ValueError,"numeric tensor"):
                    prov.read_numeric(tag,raw,info)

    def test_latched_counters(self):
        case = replace(CASE,count=2)
        j = dict(tag="lc")
        o = np.zeros((2,24))
        o[:,4],o[:,6],o[:,8],o[:,11] = 143,100.,1.,500000.
        o[:,13],o[:,15] = (2,2),3
        row = dict(extra_batches=3,projects=0)
        f = np.zeros(2)
        signals.monitor(case,j,o,f,1,row,None,0.)
        for column,bad in ((6,1.e5),(11,1.),(13,4),(14,1),(15,2)):
            edited = o.copy()
            edited[0,column] = bad
            with self.assertRaises(ValueError):
                signals.monitor(case,j,edited,f,1,row,None,0.)
        o[:,15] = 5
        with self.assertRaises(ValueError):
            signals.monitor(case,j,o,f,1,dict(row,extra_batches=5),None,0.)

    def test_exact_and_joint(self):
        item = dict(within=True,candidate_failed=0,base_failed=7,exact_two_sided=2/2**7,common=43,low975=.02)
        self.assertTrue(p.audit50.decision(item)["joint"])
        for change in (dict(within=False),dict(candidate_failed=1),dict(base_failed=0),
                       dict(exact_two_sided=.025),dict(common=0,low975=None),dict(low975=0)):
            self.assertFalse(p.audit50.decision(dict(item,**change))["joint"])

    def test_both_failure_causes_and_no_pairs(self):
        with TemporaryDirectory(dir=LOCAL) as name:
            args = fixture(Path(name))
            r,data,tables = audit.recalculate(**args)
            self.assertEqual(r["draws"],50000)
            self.assertEqual(list(r["checkpoints"]["generations"]),["8","4"])
            self.assertEqual(r["full_vs"]["lc"]["common"],2)
            self.assertIsNone(r["full_vs"]["epd"]["low975"])
            self.assertEqual(r["full_vs"]["epd"]["common"],0)
            self.assertFalse(r["formal"]["epd"]["joint"])
            self.assertEqual(r["native"][1]["successful"],0)
            self.assertEqual(r["native"][1]["nonfinite"],4)
            self.assertIsNone(r["native"][1]["div_mean"])
            self.assertEqual(r["failure_events"]["lc"][1]["effective"],428)
            self.assertEqual(r["failure_events"]["lc"][1]["native_step"],999)
            self.assertEqual(r["native"][0]["extra_batches"],1)
            self.assertEqual(len(tables["even_pairs"]),216)
            self.assertEqual(len(tables["amortized"]),56)
            self.assertEqual(len(tables["survival"]),72)
            self.assertAlmostEqual(r["methods"]["ladder"]["log_E"],2*math.log(1.06))
            folder = args["folder"]
            with self.assertRaises(ValueError):
                prov.sealed(folder)
            publish(folder,data,tables)
            prov.sealed(folder)
            out = audit.compare(folder,r,data,tables)
            self.assertEqual(out["mismatches"],0,out["examples"])
            self.assertTrue(out["needs_native_review"])
            json.dumps(out,allow_nan=False,default=lambda x:x.item())
            bad = rows(folder/"decision.csv")
            bad[0]["common"] = 9
            write_csv(folder/"decision.csv",bad)
            self.assertEqual(audit.compare(folder,r,data,tables)["mismatches"],1)
            with (args["cache"]/"epd-0.npz").open("ab") as f:
                f.write(b"bad")
            with self.assertRaisesRegex(ValueError,"checkpoint checksum"):
                audit.recalculate(**args,reps=13)

    def test_healthy_and_cli(self):
        with TemporaryDirectory(dir=LOCAL) as name:
            root = Path(name)
            args = fixture(root,healthy=True)
            r,data,tables = audit.recalculate(**args,reps=111)
            folder = args["folder"]
            self.assertFalse(r["needs_native_review"])
            for tag in NET:
                self.assertTrue(r["formal"][tag]["accuracy"])
                self.assertFalse(r["formal"][tag]["stability"])
                self.assertEqual(r["full_vs"][tag]["exact_two_sided"],1.)
            self.assertEqual(r["native"][0]["checked_steps"],0)
            publish(folder,data,tables)
            c = args["case"]
            args["cache"].rename(root/c.name)
            checked = [args[k] for k in ("run","cfg","jobs","info","code")]
            checked[3].update(seal=digest(folder/"complete.json"))
            target = root/"report.json"
            argv = ["audit.py","--out",target,"--work",root,"--spool",root,"--starts",root,
                    "--cache",root,"--folder",folder,"--pinned",SHA,"--parent",SHA,"--cascade",SHA]
            with (patch.object(audit,"CASE",c),patch.object(audit,"inspect",return_value=checked),
                  patch.object(audit.tail,"opened",return_value=(args["stream"],args["meta"])),
                  patch.object(audit,"recalculate",partial(audit.recalculate,root=root,reps=111,side=72)),
                  patch.object(sys,"argv",list(map(str,argv))),redirect_stdout(StringIO())):
                audit.main()
            outcome = load(target)
            self.assertEqual(outcome["status"],"ok")
            self.assertEqual(len(outcome["checked_rows"]),16)
            self.assertEqual(outcome["mismatches"],0)


if __name__=="__main__":
    unittest.main()
