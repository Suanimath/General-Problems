"""Two independent reductions of the LI panel. The full-plane pass determines all physical checks."""
from __future__ import annotations

from panel import (np, check, digest, array_id, paired, steps, schedule, counter, orders, bind,
                   match_fields, RTOL, ATOL)
from reserve_fields import source
from sweep_fields import distance
from audit_stats import contrasts
from audit_sweep import Checks, KEYS


def even_native(x, case, keep):
    use = case.even()
    out = np.full(x.shape[1:], np.nan)
    part = x[use[0]:use[-1]+1:2,keep]
    check(len(part) == len(use) and len(use) > 1, "even quadrature")
    out[keep] = (.5*part[0]+np.add.reduce(part[1:-1],axis=0)+.5*part[-1])/(len(use)-1)
    return out


def even_errors(x,y,k):
    vals = distance(x,y,k)
    a,b = (u[...,1:k+1] for u in (x,y))
    vals["d_E"], vals["d_Z"] = (np.linalg.norm(a-b,axis=-1)/np.linalg.norm(b,axis=-1)).T
    return vals


def curl_normal():
    """Euclidean norm of each row of the LI observation map from two complex face velocities."""
    a = np.arange(-31,32,dtype=float)
    q = np.add.outer(a*a,a*a)
    p = (a/np.sinc(a/64))**2
    norm = np.exp(-q*(4*np.pi/64)**2/24)*np.sqrt(np.add.outer(p,p))
    check(0 < norm.max() < 14., "speed certificate")
    return norm


class Evaluation(orders.Orders):
    def __init__(self,jobs):
        super().__init__(jobs)
        self.even = {}
        self.saved = []
        self.dual = {}
        self.norm = curl_normal()
        self.max_ratio = 0.
        self.both = {}
        self.issues = []

    def public(self,case,grid,run,folder,cache,stream,meta,side):
        # orders.source uses a declared-order half FFT and the original one-pass signed projection.
        s,m,one,self.refs,dups = self.source(case,grid,stream,run,meta,side)
        path = cache/"reference_inputs.npz"
        check(digest(path) == (folder/"reference_inputs.sha256").read_text().split()[0],
              "cached reference changed")
        with np.load(path, allow_pickle=False) as z:
            check(set(z.files) == {"initial","first","shells","moments"}, "reference layout")
            w,first,ss,mm = [z[k] for k in ("initial","first","shells","moments")]
        check(w.shape == first.shape == (case.count,64,33) and w.dtype == first.dtype == np.complex128
              and ss.dtype == mm.dtype == np.float64 and array_id(w) == run["input"]
              and array_id(first) == array_id(self.first)
              and [array_id(q) for q in w] == [item["input"] for item in run["ids"]],
              "initial and first raw projections")
        for label,ours,theirs in (("shells",s,ss),("moments",m,mm),("first",one,grid.complete(first)),
                          ("half_shells",self.shells,ss),("half_moments",self.moments,mm)):
            self.dual[label] = match_fields.near(ours,theirs,("public",label))
        # Thresholds use the saved initial observables to reproduce the exact 100x convention.
        # The fully independent LI reduction is also checked on the same threshold.
        clean = np.zeros(case.count,dtype=bool)
        data = self.reduce_both(case,grid,s,m,one,one,clean,clean.astype(int))
        self.public_info = dict(sha256=digest(path), differences=dict(self.dual),
                                repeated_initial_pairs=dups, raw_frames=(case.horizon+1)*case.count)
        return data, (w,one,ss[0],mm[0])

    def speed(self,case,job,o,*args):
        keys = match_fields.li_monitor(case,job,o,*args)
        self.live = o[:,5] == 0
        self.bound = o[:,11]
        return keys

    def sample(self,grid,q,ok,s,m,peak):
        if self.labels[len(self.data)] == "li":
            self.saved.append((s.copy(),m.copy()))
        fields = match_fields.sample_harmonics(grid,q,ok,s,m,peak)
        if self.labels[len(self.data)] == "li" and self.live.any():
            # Across all signed Fourier modes sum |curl_k|^2 / |symbol_k|^2 <= V.
            # Jensen gives the same inequality for a half-step face average.
            x = fields[self.live]
            a = np.divide(abs(x),self.norm,out=np.zeros_like(x.real),where=self.norm>0)
            lo = np.sum(a*a,axis=(1,2))
            upper = self.bound[self.live]
            check(np.all(lo <= (1.+5.e-5)*upper), "inconsistent LI face energy envelope")
            ratios = np.divide(lo,upper,out=np.zeros_like(lo),where=upper>0.)
            self.max_ratio = max(self.max_ratio, float(ratios.max()))
        return fields

    def reduce_both(self,case,grid,s,m,one,actual,bad,first_over):
        tag = self.labels[len(self.data)]
        # All floats in the archive are checked against signed spectra and direct physical moments.
        full = match_fields.reduce_both(case,grid,s,m,one,actual,bad,first_over)
        if tag == "li":
            check(len(self.saved) == case.horizon,"missing LI outputs")
            s = np.concatenate((s[:1],np.stack([x for x,_ in self.saved])))
            m = np.concatenate((m[:1],np.stack([y for _,y in self.saved])))
            self.saved.clear()
        # Preserve the separate ranking path from the pinned deviator audit.
        other = self.reduce(case,grid,s,m,one,actual,bad)
        for name,value in other.items():
            self.verify(name,value,full[name])
        target = self.shells if tag == "public" else s
        ev = even_native(target,case,~bad)
        self.verify("even",ev,full["even"])
        self.even[tag] = dict(even=ev)
        return full

    def recover(self,*args):
        call = bind(match_fields.recover, advances=steps, spectral_monitor=counter.monitor,
                    reduce_both=self.reduce_both, sample_harmonics=self.sample, li_monitor=self.speed)
        return call(*args)

    def even_pairs(self,case,data,masks,reps):
        for tag,item in data.items():
            physical = distance(item["even"],data["public"]["even"],case.n//2)
            native = even_errors(self.even[tag]["even"],self.even["public"]["even"],case.n//2)
            for key,val in physical.items():
                self.verify("even_errors",val,native[key])
            self.both[tag] = (physical,native)
        return bind(paired.even_scores,distance=even_errors)(case,self.even,masks,reps)

    def compare(self,case,jobs,cfg,data,masks,entries,prices,clocks,reps):
        call = bind(paired.comparisons, schedule=schedule, marginal=self.marginal, even_scores=self.even_pairs)
        methods,tables = call(case,jobs,cfg,data,masks,entries,prices,clocks,reps)
        # Test sign sensitivity of exact wins/ties separately from floating-point closeness.
        for key in ("pairs","even_pairs"):
            for row in tables[key]:
                t,b,metric = [row[z] for z in ("tag","base","metric")]
                if t > b:
                    continue
                def delta(tag):
                    pair = (self.both[tag] if key == "even_pairs" else
                            (self.physical[tag], self.native[tag]))
                    return np.stack([p[metric] for p in pair])
                a,z = delta(b)-delta(t)
                changed = np.flatnonzero(np.isfinite(a) & (np.sign(a) != np.sign(z)))
                if len(changed):
                    self.issues.append(dict(table=key,tags=[t,b],metric=metric,indices=changed.tolist(),
                                            signed=a[changed].tolist(),declared=z[changed].tolist()))
        direct = contrasts(case, "ladder", {t:self.physical[t] for t in jobs},
                           masks,prices,np.ones(case.count,bool))["li"]
        self.info = dict(public=self.public_info, li_max_symbol=float(self.norm.max()),
                         li_max_lower_over_peak=self.max_ratio, order_changes=self.issues,
                         max_order_error=self.worst, signed_contrast=direct)
        return methods,tables


class FullChecks(Checks):
    table = bind(Checks.table,KEYS=dict(KEYS,amortized=("tag","base")))


inspect_results = bind(paired.inspect_results,Checks=FullChecks)
effective = bind(paired.effective,advances=steps)

