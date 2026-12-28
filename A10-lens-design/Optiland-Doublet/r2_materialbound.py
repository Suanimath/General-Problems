"""A discrete exclusion around a physical prescription, allowing arbitrary refocus.

Outward intervals on 7 independent mechanical coordinates, all triples in the
frozen material set and a fixed front vertex pupil. Bounds refer to the real
finite-grid score, with binary64 quadrature nodes and spectral data as inputs.
"""
from r2_extended import extend
extend()
import numpy as np
import sys,json,time
from fractions import Fraction as Q
from pathlib import Path
from base import unique,V,G,names
from r2_path import box,Interval as I,PathCheck,bracket,grid,down,up


REF=json.loads(Path('models/r2edge.report.json').read_text())
ROWS=REF['prescription']['surfaces'][1:]
RADII=[z['radius_mm']for z in ROWS]
THICK=[z['thickness_after_mm']for z in ROWS]
GREF=np.array([z['refractive_indices_FdC']for z in REF['geometry']['elements']])
IREF=np.array([next(k for k in unique if np.array_equal(G[k],r))for r in GREF])


def sorted_glass():
    labels=unique[np.argsort(V[unique])]
    n=box(G[labels])
    assert np.min(n.l)>1.
    assert np.min((n[:,0]-n[:,2]).l)>0.
    v=(n[:,1]-1.)/(n[:,0]-n[:,2])
    margin=np.min(down(v.l[1:]-v.h[:-1]))
    assert margin>0.
    return labels,float(margin)


def mechanical(n,m,delta,comp):
    r=list(map(box,RADII));t=list(map(box,THICK))
    if comp:
        for j,x in enumerate((n,m)):
            h=box(GREF[j,1])
            u=(x-1.)/(h-1.)
            r[2*j]*=u;r[2*j+1]*=u
            t[2*j]*=x/h
    dr=I(-delta.h,delta.h)
    return [1./(a+dr)for a in r],[a+dr for a in t[:3]]


def ray(n,m,c,t):
    a=1.-t[0]*c[0]*(n-1.)/n
    p=(n-1.)*(c[0]-a*c[1])
    b=a-t[1]*p
    v=-p-b*(m-1.)*c[2]
    A=b+t[2]*v/m
    F=-v-A*(m-1.)*c[3]
    return F,A,p


def prelim(labels,delta,comp):
    n=box(G[labels,1])
    c,t=mechanical(n,n,delta,comp)
    p=ray(n,n,c,t)[2]
    assert np.max(p.h)<0.
    print('negative first power upper',float(np.max(p.h)))
    ia,ib=np.triu_indices(len(labels),1)
    feasible=[]
    stats=dict(raw=len(ia),efl_pass=0,fc_pass=0,power1_upper=float(np.max(p.h)))
    for j in range(0,len(ia),32768):
        sl=slice(j,j+32768)
        i,k=labels[ia[sl]],labels[ib[sl]]
        n,m=box(G[i,1]),box(G[k,1])
        c,t=mechanical(n,m,delta,comp)
        F,_,_=ray(n,m,c,t)
        mask=((101.*F).h>=1.)&((99.*F).l<=1.)
        if not mask.any():continue
        i,k=i[mask],k[mask]
        stats['efl_pass']+=len(i)
        c,t=mechanical(box(G[i,1]),box(G[k,1]),delta,comp)
        f,A,_=ray(box(G[i,0]),box(G[k,0]),c,t)
        g,B,_=ray(box(G[i,2]),box(G[k,2]),c,t)
        # Multiplication form also retains any pair whose power box crosses zero.
        test=10.*(A*g-B*f)
        maxprod=(f*g)
        bound=np.maximum(abs(maxprod.l),abs(maxprod.h))
        ok=(test.l<=bound)&(test.h>=-bound)
        stats['fc_pass']+=int(ok.sum())
        if ok.any():feasible.append(np.stack((i[ok],k[ok]),axis=1))
    survivors=np.vstack(feasible)
    assert np.all((survivors==IREF).all(axis=1).sum()==1)
    print('pre-filter',stats)
    return survivors,stats


def content(x):return (x.l+x.h)*.5


def moment(x,w,den):return x-(x*w).total()/den


def metric(i,delta,comp,gridvals,refine=0):
    trace=PathCheck(REF,RADII[3],THICK[3])
    x,y,q=gridvals
    w=box(q/q.sum())/3.
    # Use actual sum of the fixed positive weights in each centroid.
    den=(w.total()*3.)
    n,m=map(box,G[i])
    trace.n[1]=n[:,None];trace.n[3]=m[:,None]
    c,t=mechanical(n[1],m[1],delta,comp)
    trace.c=c;trace.t=t+[box(THICK[3])]
    trace.dc=box(0.);trace.dt=box(1.)
    a,b,d=box(0.),box(0.),box(0.)
    sample=[]
    for angle in (0.,1.5,3.):
        xy=trace.trace(x,y,angle,0.,True)
        sample.extend(zip(xy[:2],xy[2:]))
    # A reference displacement chosen numerically only changes the coordinate
    # origin. It is *not* used as a certificate of optimality.
    h,h2=0.,0.
    for z,v in sample:
        z,v=map(content,(z,v))
        z-=(w.l*z).sum()/content(den)
        v-=(w.l*v).sum()/content(den)
        h+=(w.l*z*v).sum();h2+=(w.l*v*v).sum()
    offset=-h/h2
    if refine:
        # Repeat the same trace directly at the selected origin to remove
        # dependency on the nominal sensor. Always use binary64 as a constant.
        origin=THICK[3]+offset
        trace.t[-1]=box(origin)
        sample=[]
        for angle in (0.,1.5,3.):
            xy=trace.trace(x,y,angle,0.,True)
            sample.extend(zip(xy[:2],xy[2:]))
        offset=0.
    for z,v in sample:
        z=moment(z+offset*v,w,den);v=moment(v,w,den)
        a+=(w*z.square()).total()
        b+=(w*z*v).total()
        d+=(w*v.square()).total()
    assert d.l>0.
    score=(a-b.square()/d)*2500./3.
    return max(0.,float(score.l)),float(score.h)


def execute(delta_str='0.00001',comp_str='0',mode='full'):
    t0=time.monotonic()
    delta=bracket(Q(delta_str));comp=bool(int(comp_str))
    labels,vsep=sorted_glass()
    print('spectra',len(labels),'Abbe separation',vsep,'compensation',comp,'box +/-',delta_str)
    eligible,stats=prelim(labels,delta,comp)
    if mode=='pre':return
    rays=grid(16,64)
    weakest=[]
    for row,i in enumerate(eligible):
        if np.array_equal(i,IREF):continue
        a,b=metric(i,delta,comp,rays)
        if a<REF['score']*1.1:a,b=metric(i,delta,comp,rays,1)
        weakest.append((a,b,*map(int,i)))
        if row%50==0:print('row',row,'lowest bound',min(weakest),'seconds',round(time.monotonic()-t0,2))
    weakest.sort()
    control=metric(IREF,bracket(Q(0)),comp,rays)
    assert control[0]<=REF['score'] and control[1]>=REF['score']-1.2e-14
    doc=dict(ref='r2edge',delta_mm=delta_str,power_compensation=comp,control_free_refocus=control,
         unique_spectra=len(labels),abbe_sep_lower=vsep,stats=stats,
         geometric_lower=min(row[0]for row in weakest),
         unresolved=sum(row[0]<=REF['score']for row in weakest),
         alternatives=[dict(first=names[i],second=names[j],lower=a,upper=b)for a,b,i,j in weakest])
    print('result',delta_str,'lower',doc['geometric_lower'],'unresolved',doc['unresolved'],'control',control,
          'smallest',doc['alternatives'][:2],'seconds',time.monotonic()-t0)
    dest='r2_boundcomp'if comp else 'r2_boundmat'
    if mode=='full'and doc['unresolved']==0:
        Path('runs/'+dest+'.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':execute(*sys.argv[1:])
