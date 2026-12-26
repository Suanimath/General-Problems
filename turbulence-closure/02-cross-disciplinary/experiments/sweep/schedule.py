"""Schedule and transform accounting. Safe to import without a GPU."""
from dataclasses import dataclass
from pathlib import Path
from numbers import Integral
import sys
import numpy as np
LOCAL=Path(__file__).resolve().parent
CLIMATE=LOCAL.parent/"climate"
sys.path.insert(0,str(CLIMATE))
from protocol import H,Case,Job,units
from run_kf import digest,array_id,save,read,lowpass,grid


@dataclass(frozen=True)
class Trial:
    tag:str
    model:str
    k:int
    family:str="sweep"
    pulse:int=0
    tail:float=.5
    reach:float=3.5
    law:str="gaussian"
    semi:bool=True
    damp:float=.025
    protect:bool=True
    edge:bool=False
    atten:float=0.
    jh_gain:float=1.

    def __post_init__(self):
        if (not isinstance(self.k,Integral) or not isinstance(self.pulse,Integral)
                or self.family not in ("sweep","wave","cn","guard","plain")
                or self.pulse<0 or self.pulse%3 or self.k<=0
                or self.family in ("sweep","wave") and self.k%4
                or self.family=="wave" and self.pulse
                or self.k*(2 if self.pulse else 1)>10000
                or self.family in ("wave","sweep") and self.model not in
                    ("fast","line","balance","visible","jh","leith","ngm4","ngm6")
                or self.edge and (self.family=="wave" or self.model not in ("line","fast","balance"))
                or self.atten and (not self.edge or self.model!="balance" or not 0<=self.atten<1)
                or self.jh_gain!=1. and (self.model!="jh" or self.family=="wave" or
                                        not 0<self.jh_gain<=4.)
                or self.law not in ("gaussian","cap","none") or not 0<self.damp<=.05
                or not 0<self.reach<=16 or not 0<=self.tail<=4):
            raise ValueError("unsupported step schedule")

    def rate(self,t):
        return self.k*(2 if t<self.pulse else 1)

    def steps(self,t):
        return self.k*(t+min(t,self.pulse))

    def first_time(self,failed):
        if not failed:
            return None
        initial=2*self.pulse*self.k
        return (failed/(2*self.k) if failed<=initial else
                self.pulse+(failed-initial)/self.k)*H

    def fft(self,n):
        if self.model=="smag":
            return 45.
        c=Case("query",n,2,0,1,0,1,1)
        base=units(c,Job(self.tag,self.model,1))
        # Five ordinary calls per step, or one per two-level step. For
        # fast/line the four extra gate transforms are shared by 4 calls.
        if self.family in ("wave","sweep"):
            return base*6/29 if self.model in ("fast","line") else base/5
        return base

    def work(self,n,t):
        return self.fft(n)*self.steps(t)


def development():
    """Strong same-time controls plus a priori ranges from the development record."""
    plans=[]
    def add(*args,**kw):
        plans.append(Trial(*args,**kw))
    for k in (96,128,160):
        for a in (2.8,3.5,4.2,5.):
            add(f"fast_{k}_{a}","fast",k,reach=a)
        for model in ("line","balance","jh","ngm6"):
            add(f"{model}_{k}",model,k)
    for k in (88,112,144):
        for model in ("fast","line","balance","jh"):
            add(f"pulse_{model}_{k}",model,k,pulse=6)
    for k in (96,128):
        add(f"cap_{k}","fast",k,law="cap")
        add(f"half_{k}","fast",k,damp=.05)
        add(f"light_{k}","fast",k,damp=.01)
        add(f"tail_{k}","fast",k,tail=.75)
        add(f"explicit_{k}","fast",k,semi=False)
        add(f"unguarded_{k}","fast",k,protect=False)
        add(f"implicit_{k}","fast",k,law="none")
        add(f"wave_{k}","fast",k,"wave")
        add(f"implicit_jh_{k}","jh",k,law="none")
    for m in ("fast","jh","ngm6","smag"):
        for k in (32,48,64):
            add(f"cn_{m}_{k}",m,k,"cn")
            if k==48:
                add(f"head_{m}_{k}",m,k,"cn",pulse=6)
    if len(set(j.tag for j in plans))!=len(plans):
        raise ValueError("repeated trial")
    return plans
