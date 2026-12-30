"""Full-aperture inverse diagnosis of the E5--E6 contact fibre.

The table contains one certified-by-substitution nominal thickness witness
per retained pair, not a minimizer over its interval. The initial map is
computed entirely anew in each experiment and counted. Contacts are actual
glass-glass refractions, both here and in the final optical oracle.
"""
from pathlib import Path
import sys,os
import numpy as np
from w5rest_interval import screen
from w5rest_chart import ROOT,N,NAMES,Anchor,put,VALID
from w5rest_solver import Budget,Timeout
from w5rest_generator import geometry
from w5rest_momentum import shoot,drain,Basis
from w5rest_trace import Kernel,normalized,physical_config
from w5rest_factor import Factor,matrix
from w5rest_profile import Profile
from w5rest_match import radial
from time import process_time,monotonic
from collections import Counter

C=(3,5)
def proposals(base,budget):
    t=process_time()
    data=base.anchor
    b=data.pair(5)
    rows,counts=screen(b,check=budget.check)
    budget.stats['ordered_pairs']+=len(VALID)**2
    budget.stats['cap_pairs']+=counts['nominal_cap']
    budget.stats['thickness_witnesses']+=len(rows)
    I=np.broadcast_to(data.ids,(len(rows),8)).copy()
    I[:,4:6]=rows[:,:2].astype(int)
    a=np.broadcast_to(data.a,(len(rows),len(data.a))).copy()
    a[:,b.sl]=b.contact(N[I[:,4],1],N[I[:,5],1],rows[:,2])
    target=matrix(data.a,N[data.ids,1],0,16)
    spectral=np.zeros(len(rows))
    for sl in range(0,len(I),1024):
        budget.check()
        pos=slice(sl,sl+1024)
        for w in range(3):
            m=matrix(a[pos],N[I[pos],w],0,16)
            if w==1:
                assert np.max(abs(m-target))<2.e-10
            else:
                delta=m-matrix(data.a,N[data.ids,w],0,16)
                delta[:,0]+=data.a[31]*delta[:,1]
                spectral[pos]+=np.sum(np.square(delta*np.array([3.,.5])*np.array([1.,.15])[:,None]),axis=(1,2))
    counts['spectral_cpu']=process_time()-t-counts['cpu']
    return I,a,spectral,counts

def scan(base,kernel,w,which='moment',maxcheck=None):
    ids,aa,spectral,counts=proposals(base,w)
    t=process_time()
    # A common ray set. All three colours and all fields retain non-zero
    # weight. Use both meridional sides, the chief and a sagittal edge ray.
    P=np.array([0,1,2,4])
    assert base.ring==4
    y=np.ascontiguousarray(base.right[:,:,P])
    left=base.front[:,:,P,:]
    candidates=[]
    for idx in np.argsort(spectral)[:maxcheck]:
        w.check()
        a=aa[idx];I=ids[idx]
        w.stats['recovery_shots']+=1
        try:
            dest,r=shoot(1,a,I,C,y)
            violation=geometry(a,C,r,True)
        except (ArithmeticError,ValueError) as e:
            w.stats['shot_invalid']+=1
            w.stats['shot_invalid_'+str(e.args[0])[:22]]+=1
            continue
        if violation>.5:continue
        w.stats['projected_pass']+=1
        dP=left[...,:2]-dest[...,:2]
        J=dest[...,10:14].reshape(dest.shape[:-1]+(2,2))
        dX=np.einsum('...ij,...j->...i',J,dP)
        center=dX[...,1].mean(axis=(1,2),keepdims=True)
        dX[...,1]-=center
        err=float(np.mean(np.square(dX))+.005*np.mean(np.square(center)))
        chroma=float(spectral[idx])
        cost=chroma if which=='matrix' else err
        merit=cost+violation**2
        candidates.append((float(merit),int(idx),chroma,err,violation))
    cap=sorted(candidates,key=lambda u:u[0])
    d=dict(covered=len(ids),eligible_for_full=len(candidates),cpu=process_time()-t,counts=counts)
    full=[]
    for score,i,chroma,err,violation in cap[:160]:
        w.check()
        I=ids[i];a=aa[i]
        try:
            args=physical_config(normalized(a,I,base.anchor),I,C)
            rim=np.zeros(len(args[0]))
            points=np.array([[kernel.beam(*args,f,j,base.P,rim) for j in range(3)]for f in base.fields])
            if points[...,6].min()<=0.:raise ArithmeticError('reverse')
            v=np.sqrt(rim)
            for j in C:v=np.insert(v,2*j-1,v[2*j-1])
            margin=max(geometry(a,C,v,False),geometry(a,C,v,True))
            if margin>.25:raise ArithmeticError('too far')
        except (ValueError,ArithmeticError):
            w.stats['shortlist_invalid']+=1
            continue
        x=points[...,:2].copy()
        z=x[...,1].mean((1,2),keepdims=True)
        tx=z-base.sensor[...,1]
        x[...,1]-=z
        miss=float(np.mean(x*x)+.005*np.mean(tx*tx))
        w.stats['real_pass']+=1
        full.append((miss+margin**2,i,dict(glasses=[NAMES[j] for j in I[4:6]],spectral=chroma,
                     matched=err,real=miss,geometry=float(margin),pred_violation=float(violation),
                     angle_bad=float(abs(tx).max()),idx=i)))
    full.sort(key=lambda r:r[0])
    return [(a,aa[i],ids[i],d) for a,i,d in full],d

def examine(key='s4ash',tag='survey5',limit='all'):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    assert tag.isidentifier()
    kernel=Kernel();drain()
    w=Budget(180.)
    a=Anchor(key);f=Factor(a)
    b=Basis(a,kernel,4)
    full,d=scan(b,kernel,w,maxcheck=None if limit=='all' else int(limit))
    p=Profile(b,w)
    d.update(tag=tag,key=key,top=[g for _,_,_,g in full[:30]],cpu_after_filter=w.elapsed())
    results=[]
    print('frontier',len(full),d['top'][:1],d['cpu_after_filter'],flush=True)
    for j,(_,row,I,g) in enumerate(full[:6]):
        x=f.invert(row,I)
        q=f.produce(x,I,contacts=C)
        delta=float(abs(q[:32]-row[:32]).max())
        assert delta<1.e-8,delta
        r=p.tryone(x,I,C)
        if r is None:continue
        h=p.solve(r,9,ridge=1.e-4)
        r=dict(seed=j,reconstruction=delta,before=r.log(),after=h.log(),x=h.x.tolist(),ids=I.tolist())
        results.append(r)
        print(j,g['glasses'],delta,r['before']['loss'],r['after']['loss'],r['after']['min_margin'],flush=True)
    records=kernel.drain();records.update(drain())
    d.update(results=results,cpu_s=w.elapsed(),wall_s=monotonic()-w.wall,stats=w.stats,counts_ray=records)
    put(ROOT/(key+'_'+tag+'.json'),d)
if __name__=='__main__':examine(*sys.argv[1:])
