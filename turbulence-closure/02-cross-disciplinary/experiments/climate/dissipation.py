"""Study true and estimated rates on the first validation trajectory only."""
import argparse
from pathlib import Path
from pilot import validation,lowpass,grid,HERE,save,Forecast,dot
from fields import reference,ft,transfers,inv
from model import candidate
import numpy as np


def cutoff_sums(w,h):
    n=len(w)
    x,y,q,_,_,_=grid(n)
    r=np.maximum(abs(x),abs(y))
    weights=1.+(x>0)
    z=np.abs(w)**2*weights
    rates=(.1+.001*q)*z
    truth=r>=h
    out=dict(z_tail=z[truth].sum(),dz_tail=rates[truth].sum(),
             de_tail=(rates[truth]/q[truth]).sum(),z_total=z.sum())
    for i in range(4,8):
        mask=(r>=h*i/8)&(r<h*(i+1)/8)
        out[f"z{i}"]=z[mask].sum()
        out[f"d{i}"]=rates[mask].sum()
    return out


def power(w,n,lib):
    x,y,_,iq,_,g=grid(n)
    w=w/g
    return lambda p:(-dot(w,p/g), -dot(iq*w,p/g))


def run(root,lib,file):
    records=[]
    for n in (32,64):
        plans={m:Forecast(lib,n,m) for m in ("band","aligned","ngm4","ngm6")}
        for i in range(0,500,5):
            field=validation(root,i)
            w=lowpass(field,n)
            raw=ft(np.array(field.T,dtype=np.float64))
            attrs=cutoff_sums(raw,n//2)
            calc=power(w,n,lib)
            row=dict(n=n,t=i,**attrs)
            for m,obj in plans.items():
                row[m+"_Z"],row[m+"_E"]=calc(obj.rhs(w))
            for tag,k in (("nonguard",dict(guard=False)),("no_tail",dict(guard=False,scale=0.)),
                          ("only_guard",dict(scale=0.))):
                _,_,a,_=candidate(w,details=True,**k)
                x,y=grid(n)[:2]
                row[tag+"_Z"],row[tag+"_E"]=calc(-1j*(x*a[3]+y*a[4]))
            records.append(row)
        for plan in plans.values():
            plan.close()
        print(n,{k:float(np.mean([r[k] for r in records if r["n"]==n])) for k in records[0]},flush=True)
    save(file,records)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for x in ("root","lib","file"):
        p.add_argument(x,type=Path)
    run(**vars(p.parse_args()))
