"""Paired 20 lp/mm upper-model and complex-OTF continuation on physical lenses.

Only the middle steps may use auxiliary bounds. Every terminal objective
comes from the original 20 lp/mm optical model. Running time includes seed
reconstruction, early ray checks, failed stages and all optimizations.
"""
from pathlib import Path
from time import monotonic
import sys,os,numpy as np
from w5rest_bench import Candidate,stage
from w5rest_solver import Budget,Timeout
from w5rest_chart import Anchor,INDEX,read,ROOT,put,NAMES,N
from w5rest_trace import Kernel,normalized
from w5rest_carry import carry,start,sha,sample
from w5rest_heal import Heal,HIGH,LOW
from w5rest_abs import front,GREY
from w5rest_major import use
from w5rest_factor import matrix

def generate(label,rng,draw=False):
    if label=='original':
        b=Anchor('s4ash')
        q=Candidate(normalized(b.a,b.ids,b),b.ids,(3,),{},[])
    elif label in ('air','inverse'):q=start(carry(),label)
    else:
        b=carry();I=b.ids.copy()
        first=label.startswith('front')
        shell=label.removeprefix('front')
        if shell=='':b=Anchor('s4ash');I=b.ids.copy()
        if shell:
            assert shell in ('shape','equal','dense','equalhigh')
            if shell.startswith('equal'):I[3]=LOW
            if shell in ('dense','equalhigh'):I[5]=HIGH
            c=-.135+(rng.uniform(-.0015,.0035) if draw else 0.)
            t=2.04+(rng.uniform(-.02,.06) if draw else 0.)
            z=Heal(b)
            a=z.make(I,.0003,t,c)
            contacts=(3,5)
        else:a=b.a.copy();contacts=(3,)
        if first:
            # Deterministic two-ray physical reconstruction; no reuse of a
            # locally fitted optimum or interpolated glass.
            ref=read(ROOT/'s4ash_reverse.json')
            I[:2]=[GREY,INDEX[ref['materials'][1]]]
            w=front(b,N[I[1],1],ref['front'][1],ref['thick'][0],ref['thick'][2])
            a[:4]=w[:4];a[16:19]=w[16:19]
        err=float(abs(matrix(a,N[I,1],0,16)-matrix(b.a,N[b.ids,1],0,16)).max())
        assert err<1.e-10
        q=Candidate(normalized(a,I,b),I,contacts,dict(matrix=err),[])
    q.metadata.update(label=label,seed_x=q.x.tolist(),catalogue=[NAMES[j]for j in q.I])
    return q

def one(folder,rev,source,method,seed,seconds):
    fp=folder/(source+'_'+method+'_'+str(seed)+'.json')
    if fp.exists():assert read(fp)['revision']==rev;return
    K=Kernel();w=Budget(seconds)
    q=generate(source,np.random.default_rng(seed),seed!=31)
    selected=None
    try:q.metadata['initial']=sample(K,q,32)
    except (ValueError,ArithmeticError) as e:
        q.metadata['seed_issue']=repr(e)
        w.stats['sparse_invalid']+=1
    events=[]
    schedule=[(.14,(True,4,5,0,120,3.e-6),None),
              (.37,(False,4,5,0,110,2.e-5),0.),
              (.54,(False,4,5,0,95,2.e-6),.46),
              (.69,(False,5,6,0,65,1.e-6),1.),
              (.885,(False,6,8,256,48,1.e-6),None),
              (.972,(False,8,10,256,24,4.e-7),None)]
    for cap,spec,alpha in schedule:
        w.settime(cap)
        aux=None
        try:
            w.check()
            if alpha is None or method=='complex':
                f=stage(K,w,q,spec,.5 if spec[1]<6 else .25)
            else:
                with use(K,alpha if method=='ramp' else 1.,method=='live' or alpha==1.) as bound:
                    f=stage(K,w,q,spec)
                aux=bound.log()
                w.stats['bound_calls']+=bound.calls
        except Timeout:
            w.stats['expired']+=1;continue
        if f is None:
            events.append(dict(spec=spec,failed=True,potential=aux))
            if spec[0]:break
            continue
        q=f
        events.append(dict(spec=spec,potential=aux,stage=q.stages[-1],x=q.x.tolist()))
        if not spec[0] and alpha is None and spec[3]==256:selected=q
    res=dict(revision=rev,method=method,source=source,seed=seed,cap=seconds,metadata=q.metadata,
        events=events,selected=selected.record() if selected else None,
        rays=K.drain(),stats=w.stats,cpu=w.elapsed(),wall=monotonic()-w.wall)
    res['over_cap']=res['cpu']>seconds
    put(fp,res)
    score=selected.stages[-1] if selected else {}
    print(source,method,seed,res['cpu'],w.stats['gradient_calls'],score.get('objective'),score.get('slack'),
          score.get('T'),flush=True)
def run(tag='phaseA',seconds='8',labels='shape,equal',methods='complex,ramp',seeds='31'):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15 and tag.isidentifier()
    assert set(methods.split(','))<={'complex','ramp','live'} and float(seconds)>=4.
    folder=ROOT/tag;folder.mkdir(exist_ok=True)
    paths=['w5rest_phasebench.py','w5rest_major.py','w5rest_carry.py','w5rest_heal.py','w5rest_bench.py',
           'w5rest_solver.py','w5rest_trace.py','w5rest_chart.py','w5rest_abs.py','w5rest_factor.py',
           'w5rest_audit.py','wave.cpp','rays.cpp','optimize.py','s4_lagrange.py','discrete.py',
           'glass.json','excluded.json','runs/bulk_power.json','models/s4ash.json',
           str(ROOT/'s4ash_reverse.json'),str(ROOT/'s4ash_carry.json')]
    spec=dict(labels=labels,methods=methods,seeds=seeds,seconds=float(seconds),precision='float64',
              cpu_core=20,nice=os.nice(0),files={p:sha(p)for p in paths})
    p=folder/'plan.json'
    if p.exists():assert spec==read(p)
    else:put(p,spec)
    rev=sha(p)
    for seed in map(int,seeds.split(',')):
        for label in labels.split(','):
            for method in np.random.default_rng(seed).permutation(methods.split(',')):
                one(folder,rev,label,str(method),seed,float(seconds))
if __name__=='__main__':run(*sys.argv[1:])
