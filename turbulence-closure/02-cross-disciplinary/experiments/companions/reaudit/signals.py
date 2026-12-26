"""Recompute archived native observations and test the equations implied by the monitors."""
from invoice import (np, check, steps, NET, bind, variant, schedule, observations as obs, paired,
                     continuity, match_fields, counter)

canonical = variant(match_fields.canonical,{
    "change <= 5.e-5":"change <= 5.e-5*max(1.,float(abs(raw).max())/32.)"})
effective = bind(paired.effective,advances=steps)
native_keys = {4:"steps_done",5:"failed_step",6:"peak",7:"rescales",8:"min_factor",
               9:"capped",10:"gap",11:"max_speed_squared",12:"roundoff",
               13:"checked_steps",14:"nonfinite",15:"extra_batches"}
SYMBOL = float(obs.curl_normal().max())


def monitor(case,j,o,f,end,row,previous,delta):
    """No test score is consulted. Check counters against the independently reconstructed grid."""
    before = previous if previous is not None else np.zeros_like(o)
    total = steps(j,end)
    first = np.where(f<=total,f,0)
    live = first==0
    prior = before[:,5]!=0
    new = ~live & ~prior
    count = int(row["extra_batches"])
    checked = o[:,13]
    diff = checked-before[:,13]
    invalid = o[:,14]
    direct = new & (invalid==0)
    dv = o[:,4]-before[:,4]
    batches = count-before[0,15]
    bound, speed = o[:,6],o[:,11]
    check(np.isfinite(o).all() and not o[:,list(set(range(24))-set(native_keys))].any()
          and not o[:,[7,9,10]].any() and np.all(o[:,8]==1.) and not int(row["projects"])
          and np.all(o[:,12]==delta) and np.array_equal(o[:,5],first)
          and np.array_equal(o[:,4],np.where(live,total,first)), "native clock")
    check(np.all(o[:,15]==count) and np.all(checked==np.floor(checked))
          and np.all(diff>=0) and np.all(diff<=dv)
          and diff.max()<=batches<=min(diff.sum(),dv.max())
          and np.all((invalid==0) | ((invalid==1)&~live))
          and np.all((diff+invalid-before[:,14])<=dv)
          and np.all((invalid[new]==1) | (diff[new]>=1))
          and len(np.unique(first[direct]))<=batches
          and np.all((checked>0)==(speed>4.e5)), "conditional transform counters")
    # Every kept nonzero mode comes with its conjugate, both paid for in Parseval.
    check(np.all((1.+5.e-5)*SYMBOL**2*speed[direct]>=2.e8),
          "impossible finite-speed failure")
    cols = [4,5,6,11,13,14]
    simple = live & (checked==0)
    check(np.array_equal(before[prior][:,cols],o[prior][:,cols])
          and np.all(speed>=before[:,11]) and np.all(bound>=before[:,6])
          and np.all(bound[~live]==1.e120) and np.all(bound[live]<=1.e4)
          and np.allclose(14*np.sqrt(speed[simple]),bound[simple],rtol=3.e-6,atol=1.e-8),
          "latched failure or Parseval bound")
    return native_keys


def face_trace(uv):
    """Independent double-precision face statistics at retained even restart boundaries."""
    x = uv.astype(float)
    a,b = (x-np.roll(x,1,axis=d) for d in (-2,-1))
    avg = lambda q:q.mean(axis=(-2,-1))
    n = avg((a*a+b*b).sum(axis=1))
    div = np.sqrt(avg((a[:,0]+b[:,1])**2)/np.where(n==0,1.,n))
    return np.column_stack((div,avg((x*x).sum(axis=1)),avg(x)))


def saved_network(case,z,o,r,t,trace):
    check(set(z.files)=={"velocities","last","frames","steps","first_bad","peak_speed2","checks",
                         "invalid_speed","peak_upper","extra_batches"}, "network state layout")
    for k,v in (("frames",t),("steps",(285*t+1)//2),("extra_batches",o[0,15])):
        check(z[k].shape==() and z[k].dtype==np.int32 and z[k]==v, ("restart clock",k))
    exact = {"first_bad":5,"peak_speed2":11,"checks":13,"invalid_speed":14,"peak_upper":6}
    for k,c in exact.items():
        good = o[:,5]==0 if k=="peak_upper" else np.ones(case.count,bool)
        dtype = np.float32 if c in (6,11) else np.int32
        x = z[k]
        check(x.shape==(case.count,) and x.dtype==dtype and np.isfinite(x).all()
              and np.array_equal(x[good],o[good,c]) and (c!=6 or np.all((x>=0)&(x<=1.e4))),
              ("restart network counters",k))
    err = retained(case,z,o,r,t)
    d = face_trace(z["velocities"])
    check(np.allclose(d,trace,rtol=1.e-4,atol=2.e-6), "restored face diagnostics")
    return dict(curl_relative=err,velocity_max_abs=np.max(abs(d-trace),axis=0).tolist())


retained = variant(continuity.learn_state,{
    'set(z.files) ==': 'set(z.files)-{"checks","peak_upper","invalid_speed","extra_batches"} =='})
recoveries = variant(continuity.recoveries,{
    'hashes = {}':'hashes, err = {}, {}',
    'if tag == "li":':'if tag in NET:',
    'err = learn_state(case,z,q["monitor"],row,blocks[gen][0])':
        'err[tag] = saved_network(case,z,q["monitor"],row,blocks[gen][0],q["trace"][-1])',
    'match_fields.canonical(case,q["li"],':'canonical(case,q["raw"],',
    'li_face_relative=err':'network=err'},saved_network=saved_network,canonical=canonical)


def traces(tag,case,x,valid):
    out = []
    for i in case.ids:
        mask = valid[:,i].copy()
        mask[:case.burn-1] = False
        a = x[mask,i]
        d = dict(tag=tag,trajectory=i,success=bool(valid[-1,i]),count=len(a),div_mean=None,
                 div_peak=None,mean_speed2=None,mean_mode_rms=None)
        # Preserve the declared FP32 reduction for matching CSVs.
        if len(a):
            d.update(div_mean=float(a[:,0].mean()),div_peak=float(a[:,0].max()),
                     mean_speed2=float(a[:,1].mean()),
                     mean_mode_rms=float(np.sqrt((a[:,2:]**2).sum(axis=1).mean())))
        out.append(d)
    return out


read_blocks = variant(match_fields.recover,{
    'learn = tag == "li"':'learn = tag in NET',
    'keys.add("li")':'keys.update(("raw","trace"))',
    'canonical(case, z["li"], length)':'canonical(case, z["raw"], length)',
    'li_monitor(case, job, o, failures, right, row, previous, delta)':
      'li_monitor(case,job,o,failures,right,row,previous,delta,z["trace"],alive,marked)',
    },canonical=canonical,advances=steps,spectral_monitor=counter.monitor)


class Evaluation(obs.Evaluation):
    reduce_both = variant(obs.Evaluation.reduce_both,{'if tag == "li":':'if tag in NET:'})
    compare = variant(obs.Evaluation.compare,{
        'np.ones(case.count,bool))["li"]':'np.ones(case.count,bool))',
        'li_max_symbol':'curl_symbol_max', 'li_max_lower_over_peak':'max_curl_fraction'},
        schedule=schedule)

    def diagnose(self,case,j,o,f,end,row,prev,delta,q,alive,marked):
        keys = monitor(case,j,o,f,end,row,prev,delta)
        check(q.shape==(*alive.shape,4) and q.dtype==np.float32 and np.isfinite(q).all()
              and not q[~alive].any() and np.all((q[...,0]>=0)&(q[...,0]<=1.0001))
              and np.all((q[...,1]>=0)&(q[...,1]<=o[:,11]*(1.+5.e-5)))
              and np.all((q[...,2:]**2).sum(axis=-1)<=q[...,1]*1.0001+1.e-10),
              (j["tag"],end,"face diagnostics"))
        # Each high sample needs a high native endpoint. The odd/even brackets
        # do not overlap, and a failing step cannot be in a surviving bracket.
        prior = prev if prev is not None else np.zeros_like(o)
        used = ((q[...,1]>4.e5*(1.+5.e-5)) & alive).sum(axis=0)
        finite_hit = (o[:,5]>0) & (prior[:,5]==0) & (o[:,14]==0)
        check(np.all(used+finite_hit<=o[:,13]-prior[:,13]),
              (j["tag"],end,"missing high-speed observation checks"))
        self.face = iter(q)
        self.history.append((q,alive,marked))
        return keys

    def sample(self,grid,q,ok,s,m,peak):
        if self.labels[len(self.data)] not in NET:
            return match_fields.sample_harmonics(grid,q,ok,s,m,peak)
        self.saved.append((s.copy(),m.copy()))
        w = match_fields.sample_harmonics(grid,q,ok,s,m,peak)
        v = next(self.face).astype(float)
        b = np.divide(abs(w),self.norm,out=np.zeros_like(w.real),where=self.norm>0.)
        # The two real face means consume energy in the nullspace of the curl.
        lo = (b*b).sum(axis=(1,2))+(v[:,2:]**2).sum(axis=1)
        check(np.all(lo<=v[:,1]*(1+5.e-5)), "reported curl requires more than available face energy")
        a = np.divide(lo,v[:,1],out=np.zeros_like(lo),where=v[:,1]>0)
        self.max_ratio = max(self.max_ratio,float(a.max()))
        return w

    def recover(self,case,grid,job,*args):
        self.history = []
        call = bind(read_blocks,reduce_both=self.reduce_both,sample_harmonics=self.sample,
                    li_monitor=self.diagnose)
        a,d = call(case,grid,job,*args)
        if job["tag"] in NET:
            x,ok,over = map(np.concatenate,zip(*self.history))
            self.velocity = traces(job["tag"],case,x,ok & (np.cumsum(over,axis=0)==0))
        return a,d


class Checks(obs.Checks):
    table = bind(obs.Checks.table,KEYS=dict(obs.KEYS,amortized=("tag","base"),
                 velocity=("tag","trajectory"),native=("tag",)))


inspect_results = variant(paired.inspect_results,{
    'expected["worst_roundoff"] = np.asarray(delta)':''}, Checks=Checks)
