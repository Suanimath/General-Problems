"""Hard constraints and held-out denser pupil on the most promising distinct pairs."""
from r2_extended import extend
extend()
from base import G,V,N,measure,save,names
from finish import solve,refine
from pathlib import Path
import numpy as np
import sys,json


def choose(src,dest,n,eps=1.e-5):
    with np.load("models/"+src+".npz")as q:
        z,i,s,c=(q[t]for t in ('z','i','s','c'))
    rows=[];seen=set();selected=[]
    for j in np.argsort(c):
        key=(int(i[j,0]),int(i[j,1]),int(s[j]))
        if key in seen:continue
        selected.append(j);seen.add(key)
        if len(selected)>=n:break
    for a in selected:
        x=solve(z[a],i[a],s[a],eps,full=False)
        x=refine(x,i[a],s[a],3,eps,nit=35)
        r,v,y=measure(x,i[a],s[a],4,eps)
        print(src,a,'rms',r,'violation',v,*[names[k]for k in i[a]],'slot',s[a])
        if v<=2.e-7 and r<6.:rows.append((r,a,x))
    assert rows
    rows.sort(key=lambda q:q[0]);results=[]
    for _,a,x in rows[:3]:
        x=refine(x,i[a],s[a],4,eps,nit=26)
        r,v,y=measure(x,i[a],s[a],5,eps)
        if s[a]in (10,15)and y[0]<=0.:continue
        if s[a]in (11,16)and y[3]>=0.:continue
        if v<1.e-8:results.append((r,a,x))
    assert results
    r,k,u=min(results,key=lambda a:a[0])
    print("winner",dest,r,"index",k,"slot",s[k],*[names[j]for j in i[k]])
    save(dest,u,i[k],s[k],k=5,eps=eps)


if __name__=="__main__":choose(*sys.argv[1:3],int(sys.argv[3]))
