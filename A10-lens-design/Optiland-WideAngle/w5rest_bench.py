"""Precommitted single-core comparison of inverse regeneration strategies.

Budget = CPU process time of all candidate-dependent calculations through
the final stage. Independent, no-feedback acceptance and convergence checks
are timed and charged separately per endpoint.
"""
import hashlib,random,platform,sys,os,json
from pathlib import Path
from time import process_time,monotonic
from dataclasses import dataclass
from collections import Counter
import numpy as np
from w5rest_chart import Anchor,ROOT,put,read,NAMES,VALID
from w5rest_trace import Kernel,physical_config,normalized,sofile as adfile
from w5rest_momentum import Basis,drain,sofile as momentumfile
from w5rest_generator import Generator
from w5rest_match import predicted,exact_arms
from w5rest_solver import Task,Budget,Timeout

MODES=('anchor','matrix','moment','shear','union','contact')
START='s4ash'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stamp(src,tag,modes,seeds,budget):
    files=['w5rest_'+name+'.py' for name in ('bench','chart','trace','momentum','solver','generator','match')]
    files+=['w5rest_momentum.cpp','rays.cpp','wave.cpp','model.py','optical.py','optimize.py','s4_lagrange.py',
            'discrete.py','moments.py','glass.json','runs/bulk_power.json','excluded.json',
            'models/'+src+'.json','models/'+src+'.report.json',str(momentumfile()),str(adfile('wave')),str(adfile('rays'))]
    text=Path('/proc/cpuinfo').read_text()
    return dict(src=src,tag=tag,methods=modes,seeds=seeds,budget_s=budget,python=platform.python_version(),numpy=np.__version__,
                affinity=list(os.sched_getaffinity(0)),nice=os.nice(0),glass_rows=len(VALID),
                cpu=next(s.split(':')[-1].strip() for s in text.splitlines() if s.startswith('model name')),
                hashes={p:sha(p)for p in files})

@dataclass
class Candidate:
    x:np.ndarray
    I:np.ndarray
    c:tuple
    metadata:dict
    stages:list
    def record(self):
        return dict(x=self.x.tolist(),ids=[NAMES[i]for i in self.I],contacts=list(self.c),start=self.metadata,stages=self.stages)
    def adapt(self,y,log):
        return Candidate(y,self.I,self.c,self.metadata,[*self.stages,log])
    def cost(self):
        return self.stages[-1].get('merit',2.) if self.stages else 1.
def ranked(entries,limit):
    return sorted(entries,key=lambda c:c.cost())[:limit]

def stage(k,w,c,spec,step=.5):
    job=Task(k,w,c.x,c.I,c.c,step=step)
    t,meta=job.stage(c.x,*spec)
    w.stats['stages']+=1
    if t is None:w.stats['failed_stages']+=1;return None
    if meta['slack']>-5.e-8:w.stats['proxy_stages_feasible']+=1
    return c.adapt(t,meta)
def follow(k,w,c,schedule,step=.5):
    for spec in schedule:
        w.check()
        z=stage(k,w,c,spec,step)
        if z is None:return None
        c=z
    return c

def one(root,rev,base,mode,seed,seconds):
    tag=f'{seed}_{mode}';path=root/(tag+'.json')
    if path.exists():
        z=read(path)
        assert z['rev']==rev
        return z
    K=Kernel();drain()
    w=Budget(seconds)
    rng=np.random.default_rng(seed)
    if mode=='anchor':
        x=np.r_[base.z['z'],base.z['efl'],base.z['fno']]
        initial=[Candidate(x,base.ids,(3,),dict(label='anchor'),[])]
    else:
        basis=Basis(base,K,4)
        gen=Generator(basis,rng,w)
        proposal=predicted(gen,mode,seconds)
        pool=exact_arms(basis,K,proposal,w)
        initial=[Candidate(x,I,c,meta,[]) for score,x,I,c,meta in pool]
    t0=w.elapsed()
    # Early restoration stage. Large sensor residuals first minimize the
    # ray spread to avoid a highly aliased OTF objective.
    coarse=[];middle=[];final=[];timing=[t0]
    w.settime(.435)
    try:
        for c in initial[:9]:
            w.check()
            w.stats['restarts']+=1
            schedule=[]
            if c.metadata.get('rmse',0.)>.012:
                schedule.append((True,4,5,0,42,2.e-6))
            schedule.append((False,4,5,0,9,4.e-6))
            v=follow(K,w,c,schedule)
            if v is not None:coarse.append(v)
    except Timeout:pass
    timing.append(w.elapsed())
    w.settime(.685)
    try:
        for c in ranked(coarse,3):
            v=follow(K,w,c,[(False,4,5,0,19,3.e-6),(False,5,6,0,18,1.e-6)])
            if v is not None:middle.append(v)
    except Timeout:pass
    timing.append(w.elapsed())
    bank=ranked(middle or coarse,2)
    w.until=w.deadline-min(.35,seconds*.03)
    try:
        for c in bank:
            for spec in [(False,6,8,256,36,1.e-6),(False,8,10,256,26,6.e-7),
                         (False,10,12,256,16,3.e-7)]:
                w.check()
                out=stage(K,w,c,spec,step=.25)
                if out is None:break
                c=out
                if final and c.metadata is final[-1].metadata:final[-1]=c
                else:final.append(c)
    except Timeout:pass
    timing.append(w.elapsed())
    target=ranked(final or middle or coarse,1)
    count=K.drain();count.update(drain())
    res=dict(method=mode,seed=seed,rev=rev,source=base.key,cap=seconds,
            stats=w.stats,timing=timing,cpu=w.elapsed(),wall=monotonic()-w.wall,
            top_sources=[q.metadata for q in initial[:5]],rays=count,
            coarse=[c.stages[-1] for c in coarse],middle=[c.stages[-1] for c in middle],
            final=[c.stages[-1] for c in final],selected=target[0].record() if target else None)
    res['over_cap']=res['cpu']>seconds
    put(path,res)
    last=target[0].stages[-1] if target else {}
    print(tag,round(res['cpu'],3),round(res['wall'],2),len(initial),len(coarse),len(middle),len(final),
          last.get('objective'),last.get('slack'),w.stats['gradient_calls'],flush=True)
    return res

def run(tag,seconds='15',seeds='31',methods=','.join(MODES),src=START):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    seconds=float(seconds);seeds=list(map(int,seeds.split(',')));methods=methods.split(',')
    assert set(methods)<=set(MODES) and seconds>=5. and tag.isidentifier()
    root=ROOT/tag;root.mkdir(exist_ok=True);f=root/'plan.json'
    plan=stamp(src,tag,methods,seeds,seconds)
    if f.exists():assert plan==read(f)
    else:put(f,plan)
    rev=sha(f)
    base=Anchor(src)
    for seed in seeds:
        order=methods.copy()
        random.Random(seed).shuffle(order)
        for mode in order:
            one(root,rev,base,mode,seed,seconds)
if __name__=='__main__':run(*sys.argv[1:])
