"""Create a graph per step size. At a rate change copy *all* persistent state."""
from time import perf_counter
import sys
import numpy as np
from schedule import H,LOCAL
from step import Sweep,modes,cp,work
from batch import Batch,work as classic
from campaign import (Dynamic,NGMR,Wave,Protected,compile_modules,build,
                      dynamic_work,ngmr_work)
from smag import Smag,work as smag_work
from smag.smag import smag_functions
sys.path.insert(0,str(LOCAL.parent/"edge"))
from geometry import EdgeCN,EdgeControl,EdgeSweep,response


def compile_all():
    t=perf_counter()
    compile_modules()
    smag_functions()
    modes()
    response()
    return perf_counter()-t


def create(j,n,b,k,restart,interval=H):
    kw=dict(n=n,batch=b,model=j.model,k=k,interval=interval)
    if j.family=="sweep":
        factory,ops=Sweep,work
        kw.update(reach=j.reach,tail=j.tail,law=j.law,semi=j.semi,damp=j.damp,
                  protect=j.protect,restart=restart)
    elif j.family=="wave":
        factory,ops=Wave,work
        kw.update(tail=j.tail)
    elif j.family in ("guard","plain"):
        factory,ops=Protected,classic
        kw.update(tail=j.tail,protect="radial" if j.family=="guard" else "plain")
    elif j.model=="smag":
        factory,ops=Smag,smag_work
    elif j.model in ("dynamic","sdmm2"):
        factory,ops=Dynamic,dynamic_work
    elif j.model=="ngmr":
        factory,ops=NGMR,ngmr_work
    else:
        factory,ops=Batch,classic
        kw.update(tail=j.tail)
    if j.edge or j.model=="jh" and j.family!="wave":
        factory={Sweep:EdgeSweep,Protected:EdgeControl,Batch:EdgeCN}[factory]
        kw.update(edge=j.edge,atten=j.atten,jh_gain=j.jh_gain)
    if abs(j.fft(n)-ops(j.model,n))>1.e-10:
        raise ArithmeticError("mismatched transform accounting")
    return build(create=factory,**kw)


def handoff(a,b,frames):
    """Copy stream-to-stream between completed blocks. Include time, never reset failures."""
    start=perf_counter()
    if a.frames!=frames or a.k*frames%b.k or a.k%b.k:
        raise ArithmeticError("change at incompatible output phase")
    a.stream.synchronize()
    with b.stream:
        b.device_start.record(b.stream)
        for key in ("w","obs","acc","stress"):
            if hasattr(a,key):
                cp.copyto(getattr(b,key),getattr(a,key))
        b.device_stop.record(b.stream)
        b.device_stop.synchronize()
        gpu=cp.cuda.get_elapsed_time(b.device_start,b.device_stop)/1.e3
    b.frames=frames
    return perf_counter()-start,gpu


class Plan:
    def __init__(self,j,n,b,interval=H):
        self.j=j
        self.engines=[]
        self.setup={}
        self.frames=0
        for k,restart in ([(j.k*2,0),(j.k,j.steps(j.pulse))] if j.pulse else [(j.k,0)]):
            e,d=create(j,n,b,k,restart,interval)
            self.engines.append(e)
            for key in ("setup_s","buffer_bytes"):
                self.setup[key]=self.setup.get(key,0)+d[key]
            if "free_before" not in self.setup:
                self.setup["free_before"]=d["free_before"]
            self.setup["free_after"]=d["free_after"]

    def current(self,frames):
        return self.engines[0 if self.j.pulse and frames<=self.j.pulse else -1]

    def block(self,x,t,nf):
        if (t<0 or nf<=0 or (x is None)!=(t!=0) or (t and self.frames!=t)
                or t<self.j.pulse<t+nf):
            raise ValueError("invalid segment or missing initial field")
        extra=gpu=0.
        e=self.current(t+nf)
        if self.j.pulse and t==self.j.pulse:
            extra,gpu=handoff(self.current(t),e,t)
        y,o,v=e.run(x,nf)
        self.frames=t+nf
        v.update(transfer_s=extra,transfer_device_s=gpu,wall_s=v["wall_s"]+extra,
                 device_s=v["device_s"]+gpu)
        return y,o,v

    def close(self):
        for engine in self.engines:
            engine.close()
        self.engines.clear()
