"""Synthetic-only tests. No real data, production imports, network or GPU."""

import ast
from dataclasses import asdict, replace
from functools import lru_cache
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]


def guard(event, args):
    if event=="open" and isinstance(args[0],(str,Path)):
        path = Path(args[0]).resolve()
        if path.is_relative_to(EXP) and not path.is_relative_to(HERE):
            if path.suffix not in (".py",".pyc",".cu",".md",".sha256"):
                raise PermissionError(path)
        if path.is_relative_to(Path("/tmp/gp-cfd.0hloznch")) and (
                path.parts[3:4] and path.parts[3]!="env"):
            raise PermissionError(path)
    if event in ("socket.connect","socket.getaddrinfo"):
        raise PermissionError("no network")


if __name__=="__main__":
    # The open audit event for a dir_fd child omits its parent directory.
    # Keep these temporary fixture names in the test area from every cwd.
    os.chdir(HERE)
    sys.addaudithook(guard)

import protocol40 as p
import restart40 as restore
import capacity as cap
import audit40 as a
from protocol40 import np,c,old,digest,rows,load,design
from strain import grid
from scipy import fft

module = importlib.util.spec_from_file_location("cascade_fixture",c.HERE/"selftest.py")
legacy = importlib.util.module_from_spec(module)
module.loader.exec_module(legacy)
from test_reserve import fake,reseal,save
SHA = "6"*64


def put(path,record):
    path.write_text(json.dumps(record,allow_nan=False,default=lambda x:x.item())+"\n")


def training_fixture(K):
    j = np.arange(1,K)
    p = np.zeros((K,K))
    for i in j:
        z = np.linspace(.5,1.,i+1)
        p[i,:i+1] = z/z.sum()/i**2
    flow = 3.*(j[:-1]*(j[:-1]+1.))**2/(2*j[:-1]+1.)*(-np.diff(1./j**3))
    return p,-np.diff(np.r_[0.,0.,flow,0.])


def definitions(env, path, names):
    targets = names.split()
    nodes = []
    for node in ast.parse((EXP/path).read_text()).body:
        key = getattr(node,"name",None)
        if isinstance(node,ast.Assign):
            key = ast.unparse(node.targets[0])
        if key in targets:
            nodes.append(node)
    assert len(nodes)==len(targets)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),path,"exec"),env)


def reference():
    # Read only public arithmetic definitions. The inherited scalar test's
    # checker also reads JSON manifests, explicitly excluded in this self-test.
    deps = SimpleNamespace(**vars(c))
    deps.pin_static = lambda: None
    env = old.bind(legacy.scalar_reference,c=deps)()
    line = dict(env)
    exec(compile((EXP/"cascade/line_model.py").read_text(),"line_model.py","exec"),line)
    env.update(build=line["build"],lru_cache=lru_cache,fft=fft)
    definitions(env,"public_dns/fields.py","grid ft resize")
    definitions(env,"transport/direct.py","fixture")
    definitions(env,"feedback/storage.py",
        "Inertia Smag moments estimate RADIAL MASS response assemble correct energy jhs_amplitude")
    definitions(env,"deviator/generate.py","one")
    definitions(env,"feedback/variant.py","radial smag")
    definitions(env,"feedback/verify_device.py","targets")
    return env


def selected(env,first=False):
    options = env["options"]()
    line = env["Model"]("line",144,.145,rate=1.5,scheme="wide4",every=4,folded=True)
    route = env["proposed"]("line",line,2)
    prev = {k:env["Route"](k,"kf",route.main,route.early) for k in design.OLD}
    older = {k:env["Entrant"](k,"kf",route.main,route.early) for k in design.EXTRA}
    env["previous"] = SimpleNamespace(plan=lambda:(prev,None),Route=env["Route"])
    env["authorized"] = lambda:(older,None)
    chosen = {k:options[t] for k,t in design.FALLBACK.items()}
    if first:
        chosen["ladder"] = options["ladder_48_115_100"]
    return env["configure"](chosen)


def test_jobs():
    _,cfg = legacy.deployment(design.select([]))
    return {j["tag"]:j for j in p.roster(cfg,SHA)["jobs"]}


class TestFeedback(unittest.TestCase):
    def test_sources(self):
        for name, expected in c.PINS.items():
            if Path(name).suffix!=".json":
                self.assertEqual(digest(EXP/name),expected,name)
        self.assertNotIn("cupy",sys.modules)
        self.assertNotIn("engine",sys.modules)
        self.assertNotIn("tally",sys.modules)

    def test_constructor(self):
        for short in (False,True):
            env = reference()
            ref = selected(env,short)
            parent = dict(jobs=[asdict(j) for j in ref.values()],primary="ladder")
            env.update(previous=lambda:(ref,None),HERE=p.ROOT,common=None,
                       PRIMARY="radial",RUN=c.CASE,SEED=c.prev.SEED,digest=digest,json=json)
            definitions(env,"feedback/storage.py","choose")
            definitions(env,"feedback/study_response.py","plan")
            with TemporaryDirectory(dir=HERE) as tmp:
                root = Path(tmp)
                put(root/"parent.json",parent)
                env.update(PARENT=root/"parent.json",LOCK=root/"child.json")
                jobs,cfg = env["plan"](True)
                made = p.roster(parent,digest(root/"parent.json"))
                self.assertEqual(c.prev.canonical(made),c.prev.canonical(cfg))
                self.assertEqual((len(jobs),len(cfg["detail"]),len(env["targets"](jobs))),(40,16,36))
                for job in made["jobs"]:
                    actual = jobs[job["tag"]].work(64,499)
                    self.assertLessEqual(abs(c.charge(job)-actual),math.ulp(actual))
                self.assertEqual(jobs["radial_quick"].k+4,jobs["radial"].k)
                self.assertEqual(jobs["ladder"].multiple,jobs["radial_quick"].multiple)
                self.assertEqual(c.verify_plans(c.CASE,{v["tag"]:v for v in made["jobs"]}),200)
            self.assertEqual(old.reserve.array_id(env["fixture"](64,432)),
                             old.reserve.array_id(p.probe()))
            self.assertEqual(old.reserve.array_id(env["fixture"](64,11)),
                             old.reserve.array_id(p.probe(11)))

    def test_patch(self):
        env = reference()
        jh = env["smag"]((EXP/"edge/response.cu").read_text()).split("\n}",1)[0]
        self.assertIn("double t[2]={};",jh)
        self.assertIn("scale*sqrt(t[0])",jh)
        self.assertIn(".95*t[1]/t[0]",jh)
        self.assertNotIn("sqrt(t[2])",jh)
        radial = env["radial"]((EXP/"transport/lowcost.cu").read_text())
        for piece in ("double projection=z.x*v.x+z.y*v.y-coeff[9*U+j]*m;",
                      "-projection*hmu/((m+eps)*(m+eps)+hmu*m)",
                      "1.+mu*bare/(bare+co[8*U+j])", "1.+mu*m/(m+coeff[8*U+j])"):
            self.assertEqual(radial.count(piece),1)

    def test_device_dispatch_without_device(self):
        env = reference()
        class NoDevice:
            def begin(self):
                self.custom_ready = True
            def launch(self,name,threads,*args):
                return name,threads,args
        env.update(Velocity=NoDevice,kernels=lambda n,scheme,kind:{kind:1})
        definitions(env,"feedback/variant.py","New")
        for tag,job in test_jobs().items():
            for preset in (job["main"],job["early"]):
                if "strength" not in (preset or {}):
                    continue
                proxy = env["New"]()
                proxy.preset = env["Smag"](**preset)
                proxy.n,proxy.kernels,proxy.spin,proxy.custom_ready = 64,{},True,False
                proxy.begin()
                proxy.begin()
                self.assertEqual(proxy.kernels,{"strain":1})
                x = p.probe()
                expected,_ = p.Closure("JHS",proxy.preset.strength).coefficients(x)
                args = (64*33,64,1.,x,1,2)
                got = proxy.launch("tuned_jh",256,*args)[2]
                m0 = np.mean(np.fft.irfft2(x,norm="forward")**2)
                self.assertIs(got[3],x)
                self.assertTrue(math.isclose(got[2]*math.sqrt(m0),expected,rel_tol=1.e-14))
                with self.assertRaises(ArithmeticError):
                    proxy.launch("tuned_jh",256,64*33,64,1.1,x,1,2)

    def test_unguarded_requests(self):
        jobs = test_jobs()
        step = c.count(jobs["radial_free"],3)
        obs = np.zeros((50,24))
        obs[:,4],obs[:,8] = step,1.
        obs[2,19:21] = 6,.03
        invoke = lambda job: c.monitor(c.CASE,job,obs,np.zeros(50),3,dict(projects=0),None)
        for name in ("radial_free","jhs22_free","eki_free"):
            self.assertEqual(invoke(jobs[name])[19],"requests")
        for name in ("radial","jhs22","eki"):
            with self.assertRaisesRegex(ValueError,"unapplied guard"):
                invoke(jobs[name])

    def test_gate(self):
        jobs = test_jobs()
        train = dict(probe="f"*64,first=dict(input="b"*64))
        ids = [old.reserve.array_id(p.probe()),train["probe"],train["first"]["input"]]
        proofs = []
        for tag in jobs:
            j = jobs[tag]
            if "strength" not in (j["main"] or {}) and tag not in p.STORAGE:
                continue
            for phase in (0,1):
                for i in range(3-phase):
                    k = j["early" if phase==0 else "main"]["k"]
                    proofs.append(dict(tag=tag,phase=str(phase),probe=str(i),k=str(k),
                                   input=ids[i],guard=str(j["main"]["guard"]),requests=1,relative=1.e-14))
        restarts = [dict(tag=tag,t=t,steps=c.count(jobs[tag],t+1),state=SHA,ledger=SHA)
                    for tag in p.RESTORE for t in (6,7)]
        hw = dict(device="mock",precision="float64/complex128",shared=True)
        stress = [dict(method=tag,projections=6,relative=1.e-12) for tag in ("jh","flux")]
        proof = dict(restart=restarts,stress=stress,count=90,hardware=hw)
        self.assertTrue(p.gate(jobs,proofs,proof,train,hw)["pressure_both_six"])
        for row,key,bad in ((proofs[1],"relative",1.e-10),(proofs[3],"input",SHA),
                           (restarts[2],"steps",0),(stress[1],"projections",0)):
            old_value = row[key]
            row[key] = bad
            with self.assertRaises(ValueError):
                p.gate(jobs,proofs,proof,train,hw)
            row[key] = old_value

    def test_reservoir(self):
        env = reference()
        records = {}
        costs,layers = [],[]
        for src,K,nu in (("kf",32,.001),("case1",64,.00005)):
            power,action = training_fixture(K)
            coeff,d,pair,avg,mass = cap.rebuild(power,action,nu)
            ref_avg,ref_cap,vals,terms = env["estimate"](power,action,nu)
            for x,y in ((avg,ref_avg),(mass,ref_cap),(d,terms["outward"]),
                        (pair,terms["paired"]),([coeff[k] for k in ("Y","C","M")],vals)):
                np.testing.assert_allclose(x,y,rtol=1.e-11,atol=1.e-15)
            records.update({src+"_power":power,src+"_action":action})
            costs.append(dict(src=src,c=coeff["c"],D=coeff["D"],theta=coeff["theta"]))
            layers.extend(dict(src=src,outward=x,paired=y) for x,y in zip(d,pair))
        with TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            fit = root/"fit"
            fit.mkdir()
            save(fit/"cost.csv",costs)
            save(fit/"coarse.csv",layers)
            np.savez(fit/"moments.npz",**records)
            invoke = old.bind(cap.inspect_profiles,c=SimpleNamespace(ROOT=root,CASE=c.CASE))
            result = invoke(test_jobs())
            self.assertEqual(len(result["kf"]["schedules"]),9)
            layers[3]["paired"] = .5
            save(fit/"coarse.csv",layers)
            with self.assertRaisesRegex(ValueError,"exterior profile"):
                invoke(test_jobs())

    def test_storage_budget(self):
        from strain import bracket
        env = reference()
        definitions(env,"transport/law.py","Operators")
        env["DT"] = {"kf":c.CASE.interval}
        power,action = training_fixture(32)
        _,_,d,avg,mass = cap.rebuild(power,action,.001)
        _,_,q,iq,mult,_ = grid(64)
        w = p.probe(12)
        w[25,13]=0.
        adv = bracket(w)
        force = np.zeros_like(q)
        force[4,0] = force[-4,0] = -2.
        jobs = test_jobs()
        for tag in p.STORAGE:
            for phase in ("early","main"):
                m = jobs[tag][phase]
                _,j,keep,r,mu,eps = cap.response(m,avg,mass,c.CASE.interval)
                shift = np.zeros_like(q)
                shift[keep] = d[j[keep]]
                h = c.CASE.interval/m["k"]
                rate = (1+(q*(h/m["cap"])**2)**8)**(-1./16.)
                L0 = .1+.001*q+shift
                op = env["Operators"](rate,np.ones_like(rate),rate,shift,rate*L0,rate*force,
                                      1./rate,1.,0.)
                tab,arr = env["assemble"]("kf",64,SimpleNamespace(**m),op,avg,mass)
                for x,y in ((r,tab.clock),(r,tab.gain),(1./r,tab.guard),(mu,arr[7]),
                            (eps,arr[8]),(r*L0,arr[9]),(r*force,tab.force)):
                    np.testing.assert_allclose(x,y,rtol=2.e-14,atol=1.e-15)
                bare = r*adv
                linear = tab.force-tab.decay*w
                rhs = bare+linear
                v,z = cap.solve_storage(w,rhs,mu,eps)
                mm = abs(w)**2
                np.testing.assert_allclose(env["correct"](w,rhs,mu,eps),v,atol=1.e-14)
                np.testing.assert_allclose(env["energy"](mm,mu,eps),z,atol=1.e-14)
                # Independent evaluation of the coefficients used by the patched kernel.
                hmu = arr[7]*(mm+2*arr[8])
                dot = (w.conj()*bare).real-arr[9]*mm
                projected = bare-dot*hmu/((mm+arr[8])**2+hmu*mm)*w+linear
                np.testing.assert_allclose(projected,v,rtol=1.e-12,atol=1.e-14)
                np.testing.assert_allclose((w.conj()*(v-rhs)).imag,0.,atol=1.e-14)
                derivative = 1.+mu*(1.-(eps/(eps+mm))**2)
                np.testing.assert_allclose(derivative*(w.conj()*v).real,
                                           (w.conj()*rhs).real,atol=1.e-14)
                sigma = (tab.decay/(1.+mu))[keep].min()
                self.assertAlmostEqual(tab.fade,math.exp(-sigma*h))
                for b,f in ((1.,1.),(iq,.25)):
                    observed = np.sum(mult*b*derivative*(w.conj()*v).real/r)
                    target = np.sum(mult*b*((w.conj()*force).real-L0*mm))
                    self.assertAlmostEqual(observed,target,places=13)
                    X = np.sqrt(np.sum(mult*b*z/r))
                    self.assertLessEqual(observed,-sigma*X**2+np.sqrt(8*rate[4,0])*f*X+1.e-12)
                trial = env["energy"](.79**2*mm,mu,eps)
                self.assertTrue(np.all(trial<=.79**2*z+1.e-14))

    def test_recovery(self):
        case = replace(c.CASE,count=3,horizon=39,burn=7)
        roster = test_jobs()
        jobs = {t:roster[t] for t in ("radial","jhs22")}
        jobs["ngm6"] = dict(tag="ngm6",main=None,early=None,src="kf",
                             baseline=dict(tag="ngm6",model="ngm6",family="cn",pulse=0,k=48))
        ids = [dict(trajectory=i,input=SHA,raw=SHA) for i in case.ids]
        spec = dict(ids=ids)
        with TemporaryDirectory(dir=HERE) as tmp:
            folder = Path(tmp)
            cache = folder/"cache"
            cache.mkdir()
            setup = [dict(tag=t,steps=c.count(jobs[t],case.horizon),k=c.clock(jobs[t])[0],
                          pulse=c.clock(jobs[t])[1],setup_s=.03,buffer_bytes=100,fft_units=50)
                     for t in jobs]
            save(folder/"setup.csv",setup)
            save(folder/"resume-4.csv",setup)
            put(folder/"complete.json",dict(data={"resume-4.csv":SHA},resumed=True,elapsed_s=10.))
            self.assertAlmostEqual(restore.restart_times(case,folder,jobs)["resume-4.csv"],.09)
            setup[0]["fft_units"]+=1
            save(folder/"resume-4.csv",setup)
            with self.assertRaises(ValueError):
                restore.restart_times(case,folder,jobs)
            x = np.stack([p.probe(10+i) for i in case.ids])
            clocks = {k:[] for k in jobs}
            snapshots = {}
            ts = []
            recs = []
            for b,(left,size) in enumerate(case.blocks()):
                for name,job in jobs.items():
                    row = dict(tag=name,block=b,wall_s=.3,
                               first=restore.array_id(restore.observed(x,job,initial=True)))
                    if b+1 in (4,8):
                        nstep = int(c.count(job,left+size))
                        obs = np.zeros((case.count,24))
                        obs[:,4],obs[:,6],obs[:,8] = nstep,1.,1.
                        obs[0,4:6] = 1
                        w = x.copy()
                        w[0] = 0.
                        filename = cache/f"{name}-{(b+1)//4%2}.npz"
                        fields = dict(completed=b+1,w=w,obs=obs,acc=0.*w)
                        if job["main"]:
                            fields["stress"] = np.zeros((3,*w.shape),dtype=np.complex128)
                        np.savez(filename,**fields)
                        point = cache/f"{name}-{b:03d}.npz"
                        np.savez(point,monitor=obs)
                        row.update(reduced=digest(point),last=restore.array_id(restore.observed(w,job)))
                        snapshots[name] = digest(filename)
                        if b+1==8:
                            for i,r in enumerate(ids):
                                recs.append(dict(tag=name,**r,steps_done=int(obs[i,4]),
                                     failed_step=int(obs[i,5]),peak=1.,rescales=0,min_factor=1.,
                                     requests=0,max_correction=0.,gap=0.,capped=0,
                                     failed_time=None if i else case.interval/c.count(job,1)))
                    else:
                        row.update(reduced=SHA,last=SHA)
                    ts.append(row)
                    clocks[name].append(row)
            save(folder/"times.csv",ts)
            b = 8
            index = dict(b=b,t=case.chunks()[b][0],states=snapshots,times=ts[:b*len(jobs)],records=recs)
            put(cache/"resume.json",index)
            restore.check_initial(x,jobs,clocks)
            got = restore.recovery(case,folder,cache,spec,jobs,clocks)
            self.assertEqual(list(got["generations"]),["8","4"])
            for key,value in (("t",22),("records",recs[1:]),("states",dict(snapshots,radial=SHA))):
                put(cache/"resume.json",dict(index,**{key:value}))
                with self.assertRaises(ValueError):
                    restore.recovery(case,folder,cache,spec,jobs,clocks)
            put(cache/"resume.json",index)
            clocks["radial"][3]["last"] = SHA
            with self.assertRaisesRegex(ValueError,"checkpoint observation"):
                restore.recovery(case,folder,cache,spec,jobs,clocks)

    def test_conditional_tables(self):
        # Double startup, a failure on and immediately after the handoff, a
        # missing method, and two identical forecasts with different identities.
        prepare = c.specialize(fake, {
            'Window("reserve", "kf", "train", 32': 'Window("next50", "kf", "train", 64',
            "side = 64":"side = 80", "2026125611+b":"2026126611+b",
            "8*(t+min(t, 6))":"8*(t+min(t, 6)*(5 if m=='strip' else 9))",
            'f["twin"][[0, 6]] = [97, 1]':'f["twin"][[0, 6, 7]] = [481, 1, 480]',
            "min(fail, 96)/16+max(fail-96, 0)/8":"min(fail,480)/80+max(fail-480,0)/8"})
        with TemporaryDirectory(dir=HERE) as tmp:
            case,folder,lock,cache,raw,meta = prepare(Path(tmp),True)
            cfg = load(lock)
            fake_jobs = test_jobs()
            def mini(tag,m):
                template = fake_jobs[tag]
                return design.entry(tag,dict(template["main"],k=8),m)
            cfg["jobs"][0:2] = [mini("radial",6),mini("ladder",10)]
            for j in cfg["jobs"][2:]:
                j.update(compressed=j["tag"]!="empty",channels={"ngm6":10,"jh":4,"empty":0}[j["tag"]])
            cfg["jobs"].extend([mini("jhs22",6),mini("eki",6)])
            jobs = {j["tag"]:j for j in cfg["jobs"]}
            cfg.update(primary="radial",detail=["radial","ladder","jhs22","eki"],
                       comparators=[t for t in jobs if t!="radial"])
            put(lock,cfg)
            spec = load(folder/"run.json")
            spec["config"] = cfg
            spec["code"]["../reserve/locked/reserve.json"] = digest(lock)
            put(folder/"run.json",spec)
            aliases = dict(radial="strip",eki="strip",jhs22="strip",ladder="twin")
            for name,source in aliases.items():
                for path in cache.glob(source+"-*.npz"):
                    shutil.copyfile(path,cache/path.name.replace(source,name))
            for file in ("setup","tracks","times"):
                path = folder/(file+".csv")
                original = rows(path)
                table = []
                for name,job in jobs.items():
                    for rec in original:
                        if rec["tag"]!=aliases.get(name,name):
                            continue
                        row = dict(rec,tag=name)
                        if file=="setup":
                            row.update(fft_units=case.count*c.charge(job,case.horizon))
                        elif file=="times":
                            block = int(row["block"])
                            order = list(np.random.default_rng(2026126611+block).permutation(list(jobs)))
                            work,full = c.workload(job,64,int(row["start"]),int(row["frames"]))
                            row.update(fft_units=case.count*work,full_charge=case.count*full,slot=order.index(name))
                        table.append(row)
                if file=="times":
                    table.sort(key=lambda row:(int(row["block"]),row["slot"]))
                save(path,table)
            reseal(folder)
            out = a.archive(folder,lock,case,digest(lock))
            spec,cfg,jobs,costs,failed,tracks,times,info = out
            info["duplicates"] = [dict(trajectory=0)]
            args = (case,folder,cache,spec,cfg,jobs,costs,failed,tracks,times)
            result,tables,data = a.BothOrders(jobs).compute(args,enumerate(raw),meta,80)
            for name,table in tables.items():
                if name=="reference":
                    table = [dict(x,max_field=0.,max_shell=0.,max_moment=0.) for x in table]
                save(folder/(name+".csv"),table)
            dst = folder/"statistics.npz"
            np.savez(dst,available=np.ones(case.count,bool),
                     **{t+"_"+k:v for t,item in data.items() for k,v in item.items()})
            (folder/"statistics.sha256").write_text(digest(dst))
            charges = [dict(tag="radial",base="jh",with_fit_s=4.)]
            save(folder/"amortized.csv",charges)
            report = a.finish(args,info,charges,enumerate(raw),meta,side=80)
            self.assertEqual((report["status"],report["blocks"],report["primary"]),("ok",28,"radial"))
            self.assertEqual(report["methods"]["ladder"]["failed"],3)
            self.assertEqual(report["methods"]["empty"]["failed"],12)
            self.assertIsNone(report["primary_vs"]["empty"]["gained"])
            self.assertEqual(report["deduplicated"]["count"],11)
            self.assertEqual(report["primary_vs"]["jh"]["exact_two_sided"],1/64)
            self.assertEqual(report["primary_vs"]["jh"]["common"],5)
            self.assertEqual(report["formal_claims"],0)
            self.assertEqual(len(report["focus"]),3)
            self.assertEqual(report["jhs22_vs_eki"]["gained"],0.)
            self.assertAlmostEqual(report["methods"]["radial"]["omega1"],.015,places=13)
            self.assertFalse(any(v["registered"] or v["meets_joint"] for v in report["primary_vs"].values()))
            self.assertTrue(report["reliability"]["0.20"]["radial"]["hits"]==12)
            self.assertTrue(report["reliability"]["0.20"]["ladder"]["hits"]==9)
            json.dumps(report,allow_nan=False,default=lambda v:v.item())
            # A fabricated formal claim must be rejected, even when all numbers agree.
            decisions = rows(folder/"decision.csv")
            decisions[0]["registered"] = True
            save(folder/"decision.csv",decisions)
            self.assertEqual(a.base.compare(folder,case,data,tables,charges)["mismatches"],1)
            # Corrupt the forecast digest, then independently falsify time, slot and work.
            before = times["radial"][0]["reduced"]
            times["radial"][0]["reduced"] = SHA
            with self.assertRaisesRegex(ValueError,"prediction hash"):
                a.BothOrders(jobs).compute(args,enumerate(raw),meta,80)
            times["radial"][0]["reduced"] = before
            original = rows(folder/"times.csv")
            for key in ("slot","dt","fft_units","transfer_s"):
                data_ = [dict(x) for x in original]
                data_[0][key] = 42
                save(folder/"times.csv",data_)
                reseal(folder)
                with self.assertRaises(ValueError):
                    a.archive(folder,lock,case,digest(lock))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("run without -O")
    unittest.main()
