"""Matched-EPD and matched-EFL controls requiring a different negative first glass."""
from r2_variants import read,load,polish,N,V,names,save,measure,transport
from pathlib import Path
import numpy as np
import csv


def run():
    base,ix,mode=load('plane')
    f=100.+base[8];eps=.000001
    z,i,s,c=map(np.concatenate,zip(*(read(tag)for tag in (
            'r2latentfit','r2condfit','r2ch','r2fcfit','r2ron0','r2orb0','r2po0'))))
    seen={ix[0]};rows=[]
    for j in np.argsort(c):
        p=i[j]
        if s[j]!=mode or p[0]in seen or V[p[0]]>V[p[1]]:continue
        x,r,v,a=polish(z[j],p,mode,eps,f)
        if v>1.e-8:continue
        before=transport(base,N[p],N[ix])
        pre,con,u=measure(before,p,mode,5,eps)
        seen.add(p[0])
        name="r2flint%02d"%len(rows)
        save(name,x,p,mode,k=5,eps=eps)
        print(name,"RMS",r,"transport",pre,"viol",con,*[names[t]for t in p])
        rows.append(dict(name=name,slot=int(mode),first=names[p[0]],second=names[p[1]],efl_mm=f,
          transport_rms_um=pre,transport_max_violation=con,optimized_rms_um=r,
          ttl_mm=sum(a[4:8]),FC_mm=abs(a[10])))
        if len(rows)>=5:break
    assert len(rows)==5
    with Path("runs/r2_flints.csv").open("w")as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


if __name__=="__main__":run()
