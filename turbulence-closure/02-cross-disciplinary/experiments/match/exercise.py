"""Drive the production file path with synthetic deterministic solver doubles."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from dataclasses import replace
import json
import numpy as np
from rules import (HERE,STABLE,OPERATIONS,canonical,array_id,read,
                   cheap,digest)
from competition_set import roster
from metrics_long import describe
import proposals
import tune
import rules
import run
import records
import grade


class TestDouble:
    """No learned library calls, no data files except the manifest of tensor shapes."""
    def __init__(self,j,n,b):
        self.j=j
        self.setup=dict(setup_s=.1,buffer_bytes=100)

    def block(self,x,t,n):
        if x is not None:
            self.last=x
        y=[]
        for i in range(n):
            # A broad power spectrum with a reproducible slight drift.
            y.append((1.+.00005*(i+t+1))*synthetic())
        o=np.zeros((30,24))
        o[:,4]=self.j.steps(t+n)
        o[:,6]=1.
        o[:,8]=1.
        if self.j.tag=="ngm6":
            o[:4,4:6]=7
            for v in y:
                v[:4]=0.
        timer=dict(wall_s=1.,device_s=.95,transfer_s=.004 if self.j.pulse==t>0 else 0.,
                   transfer_device_s=.003 if self.j.pulse==t>0 else 0.)
        z=np.stack([self.last]+y)
        self.last=y[-1]
        return z,o,timer

    def close(self):
        pass


def synthetic():
    v=np.random.default_rng(53).normal(size=(30,64,64))
    a=np.fft.rfft2(v,norm="forward")
    a[:,32,:]=a[:,:,32]=a[:,0,0]=0.
    return canonical(a)[0]


class LIStub:
    def __init__(self,*args,**kw):
        self.manifest=json.loads((HERE.parent/"learned"/"tensors.json").read_text())
        self.info=dict(conv=7,fft=3,ifft=3,bits=32,graph_mac=OPERATIONS,
                       precision="highest",backend="gpu",synthetic=True)
        self.setup=dict(setup_s=.1,compile_s=.07)

    def block(self,x,t,n):
        if x is not None:
            self.last=x
        v=synthetic()
        p=np.arange(t+1,t+n+1)
        f=v[:,None]*(1.+.001*p[None,:,None,None])
        f[0]=0.
        f[1,p>=11]*=11
        raw=f.astype(np.complex64)
        q,delta=canonical(raw.swapaxes(0,1))
        a=np.concatenate([self.last[None],q])
        self.last=a[-1]
        bad=np.zeros(30,int)
        bad[0]=11
        speed=np.ones(30)
        speed[0]=np.inf
        aux=dict(speed=speed,bad=bad,bound=rules.physical_check(speed,bad),
                 raw=raw,max_roundoff=delta)
        return a,aux,dict(wall_s=2.,device_s=1.9,transfer_s=0.,transfer_device_s=0.)

    def close(self):
        pass


def test_campaign(base):
    c=replace(STABLE,burn=4,horizon=18)
    w=synthetic()
    ids=[dict(trajectory=i,raw=array_id(x),input=array_id(x)) for i,x in enumerate(w)]
    def inputs(*args):
        return w.copy(),ids,array_id(w)
    def truth(*args):
        s,t=describe(w)
        return (np.stack([s]*19),np.stack([t]*19),w),[dict(trajectory=i,sha="sample") for i in c.ids()]
    alt=proposals.proposed(dict(layer=None,ijh="ijh128_135",safe="safe163",rapid=None))
    choice=dict(micro=cheap("micro",56,.165,1.),small=proposals.alias(tune.designs()["small145_200"],"small"))
    entries,_=roster(STABLE,alt,choice)
    # The short fixture intentionally cannot amortize the two startups.
    cfg=rules.describe(c,entries,"micro")
    out=base/"out"/c.name
    cache=base/"cache"/c.name
    with patch.object(rules,"CONFIGS",(c,)),patch.dict(run.__dict__,dict(
        load_input=inputs,required=lambda c:(entries,cfg),Executor=TestDouble,Inference=LIStub,
        device_info=lambda:{"device":"MOCK"},compile_plan=lambda j:.02,stamp=lambda c:{},
        cp=SimpleNamespace(get_default_memory_pool=lambda:SimpleNamespace(free_all_blocks=lambda:None))
        )),patch.dict(grade.__dict__,dict(load_input=inputs,truth=truth)),patch.object(
                      records,"pins",lambda c:{}):
        run.solve(c,base,base,out,cache,False)
        header,rows,price,times=records.locked(c,entries,cfg,out)
        grade.pack(c,header,entries,rows,times,out,base,base,base,cache)
        grade.adjudicate(c,out,entries,cfg,rows,price,times)
        results={r["tag"]:r for r in read(out/"means.csv")}
        assert results["li"]["failures"]=="2"
        assert results["ngm6"]["failures"]=="4"
        failures=[r for r in read(out/"effective.csv") if r["tag"]=="li"]
        assert failures[0]["failed_step"]=="11" and failures[1]["first_over"]=="11"
        old=digest(out/"pairs.csv")
        grade.adjudicate(c,out,entries,cfg,rows,price,times)
        assert digest(out/"pairs.csv")==old
        f=out/"times.csv"
        f.write_bytes(f.read_bytes()+b" ")
        try:
            records.locked(c,entries,cfg,out)
        except ValueError:
            pass
        else:
            raise ArithmeticError("unsealed ledger was accepted")
        print("synthetic competition with solver, output and file faults passed")


if __name__=="__main__":
    with TemporaryDirectory() as tmp:
        test_campaign(Path(tmp))
