"""Optimize distinct real catalogue candidates; matched-EFL and stop controls."""
from r2_extended import extend
extend()
from base import N,V,measure,save,load,names
from finish import solve,refine
from r2_curvature import transport
from pathlib import Path
import numpy as np
import sys,json,csv


def read(tag):
    with np.load('models/'+tag+'.npz')as f:
        return [f[v]for v in ('z','i','s','c')]


def polish(x,i,s,eps,fixed=None):
    for k,n in [(2,62),(3,38),(4,24)]:
        z=refine(x,i,s,k,eps,nit=n,fixed_f=fixed)
        r,v,a=measure(z,i,s,k,eps)
        if v<1.e-6 and r<8:x=z
    if s in (5,6,7,8,15,16):
        x[2]=x[1];x[4]=0.
    if s!=4:x[7]=.5
    r,v,a=measure(x,i,s,5,eps)
    if fixed is not None:assert abs(a[9]-fixed)<1.e-9
    return x,r,v,a


def specific():
    for src,label,slots in [('r2bondfit','r2bond',[6,15,16,8]),('r2midfit','r2air',[1,2,4])]:
        z,i,s,c=read(src)
        for mode in slots:
            pick=np.flatnonzero(s==mode)
            if not len(pick):continue
            order=pick[np.argsort(c[pick])]
            eps=.0004 if mode==4 else .00001
            solutions=[];seen=set()
            for j in order:
                pair=tuple(i[j])
                if pair in seen:continue
                seen.add(pair)
                x,r,v,state=polish(z[j],i[j],mode,eps)
                print(src,mode,j,"RMS",r,"max violation",v,*[names[k]for k in pair])
                if v<1.e-8 and r<4.:
                    solutions.append((r,j,x))
                if len(seen)>=2 and solutions:break
                if len(seen)>=8:break
            if not solutions:
                print("No accurate candidate",label,mode);continue
            val,k,x=min(solutions,key=lambda e:e[0])
            dest=label+str(mode)
            save(dest,x,i[k],mode,k=5,eps=eps)
            print("saved",dest,val,*[names[t]for t in i[k]])


def matched():
    z,i,s,c=map(np.concatenate,zip(*(read(tag)for tag in (
            'r2latentfit','r2condfit','r2ch','r2fcfit','r2ron0','r2orb0'))))
    base,ix,mode=load("plane")
    f=100.+base[8];eps=.000001
    seen=set();records=[]
    for j in np.argsort(c):
        p=tuple(i[j])
        if s[j]!=mode or p in seen:continue
        seen.add(p)
        x,r,v,a=polish(z[j],i[j],mode,eps,f)
        if v>1.e-8:continue
        before=transport(base,N[i[j]],N[ix])
        pre,con,u=measure(before,i[j],mode,5,eps)
        name='plane'if np.array_equal(i[j],ix) else 'r2pair%02d'%len(records)
        if name!='plane':save(name,x,i[j],mode,k=5,eps=eps)
        print(name,"RMS",r,"transport",pre,"viol",con,*[names[t]for t in p])
        records.append(dict(name=name,slot=int(mode),first=names[p[0]],second=names[p[1]],
          efl_mm=f,transport_rms_um=pre,transport_max_violation=con,optimized_rms_um=r,
          ttl_mm=sum(a[4:8]),FC_mm=abs(a[10])))
        if len(records)>=6:break
    assert records[0]['name']=='plane' and len(records)==6
    with Path("runs/r2_swap.csv").open('w')as fp:
        w=csv.DictWriter(fp,fieldnames=records[0]);w.writeheader();w.writerows(records)


if __name__=="__main__":
    if sys.argv[1]=="matched":matched()
    else:specific()
