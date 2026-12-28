"""Gradient-projected residual lower bounds over larger seven-coordinate boxes."""
from r2_boundgpu import setup,raw,inputs,pack
from r2_materialbound import IREF,REF,bracket,Q,G,names,content,I,box
from r2_boundder import refine
from duty import pace
from pathlib import Path
import cupy as cp
import time,sys,json,hashlib
import numpy as np


def compile_dual():
    # Store two intermediate center image coordinates and their first moments.
    # All other operations and summation orders match the basic bound kernel.
    src=Path('r2_boundkernel.cu').read_text()
    for old,new in (
        ('double *output,int *valid_out)','double *output,int *valid_out,double *center,double *means)'),
        ('sw=sw+weight;',"""
          const int h=4*((3*lens+field)*3072+q);
          center[h]=x.a;center[h+1]=x.b;center[h+2]=y.a;center[h+3]=y.b;
          sw=sw+weight;"""),
        ('output+=6*(lens*3+field);',"""
          const I mx=local[1]*norm,my=local[2]*norm;
          means+=4*(lens*3+field);
          means[0]=mx.a;means[1]=mx.b;means[2]=my.a;means[3]=my.b;
          output+=6*(lens*3+field);""")):
        assert src.count(old)==1
        src=src.replace(old,new)
    cuda=cp.RawModule(code=src+Path('r2_support.cu').read_text(),
         options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    return cuda.get_function('allpairs_bound'),cuda.get_function('dual_support')


def block(i,delta,comp,K,dual):
    g=np.ascontiguousarray(G[i])
    nominal,reference=inputs(i,bracket(Q(0)),comp)
    broad,_=inputs(i,delta,comp)
    _,v0,(_,B0,C0)=raw(g,nominal,reference,*K,extra=True)
    assert v0.all()
    reference[:,0]-=content(B0)/content(C0)
    _,v,(_,B,C)=raw(g,broad,reference,*K,extra=True)
    assert v.all()
    b=len(g)
    c=cp.empty((b,3,3072,4))
    m=cp.empty((b,3,4))
    nominal_coeff=cp.empty((b,3,3,2));gradient=cp.empty((b,3,7,2,2))
    valid=cp.ones(b,dtype=cp.int32)
    devg,devref=cp.asarray(g),cp.asarray(reference)
    k,pupil,angles=K
    dual[0]((b,3),(256,),(devg,cp.asarray(nominal),devref,pupil,angles,nominal_coeff,valid,c,m))
    pace(cp)
    dual[1]((b,3,7),(256,),(devg,cp.asarray(broad),devref,pupil,angles,c,m,gradient,valid))
    assert valid.get().all()
    def fields(t):
        values=t.get()
        assert np.isfinite(values).all() and np.all(values[...,0]<=values[...,1])
        a=I(values[...,0],values[...,1])
        return a[:,0]+a[:,1]+a[:,2]
    center=fields(nominal_coeff)
    nominalA,nominalB,nominalC=[center[:,j]for j in range(3)]
    D=fields(gradient)
    def bound(initial,j):
        u=D[:,:,j]
        mag=np.maximum(abs(u.l),abs(u.h))
        r=sum(box(mag[:,l])for l in range(7))*delta
        return initial+I(-r.h,r.h)
    P=bound(nominalA,0);H=bound(nominalB,1)
    assert min(C.l)>0. and min(nominalA.l)>0.
    s=(P-H*B/C).square()/nominalA*2500./3.
    val=(nominalA-nominalB.square()/nominalC)*2500./3.
    assert np.all(s.l<=val.h)
    return np.column_stack([np.maximum(0.,s.l),val.l,val.h])


def transform(tag,limit=0,part=0,total=1):
    t=time.monotonic()
    with np.load('models/'+tag+'.npz')as data:
        i,scores,valid=(data[k]for k in ('i','bounds','valid'))
    assert valid.all()
    doc=json.loads(Path('runs/'+tag+'.json').read_text())
    assert doc['sha256']==hashlib.sha256(Path('models/'+tag+'.npz').read_bytes()).hexdigest()
    comp=doc['power_compensation']
    delta=bracket(Q(doc['delta_mm']))
    select=np.flatnonzero(scores[:,0]<.00455)
    print('path',tag,'subset',len(select),'workers',total,'this',part)
    select=np.array_split(select,total)[part]
    if limit:select=select[:limit]
    K=setup();dual=compile_dual()
    output=[]
    for j in range(0,len(select),80):
        pace(cp)
        ids=select[j:j+80]
        z=block(i[ids],delta,comp,K,dual)
        output.append(z)
        if j%800==0:print(j,'sample',z[:,0].min(),'elapsed',time.monotonic()-t)
    x=np.concatenate(output)
    new=np.maximum(x[:,0],scores[select,0])
    worst=np.argsort(new)
    print('unresolved',np.sum(new<=REF['score']),'lower',new.min(),'elapsed',time.monotonic()-t)
    for k in worst[:4]:
        j=select[k]
        print('inspect',j,'nominal',x[k,1:].tolist(),'lower',new[k],*(names[r]for r in i[j]))
    if limit:return
    target=tag+'cert'+str(part)
    np.savez_compressed('models/'+target+'.npz',subset=select,data=x)


if __name__=="__main__":
    if sys.argv[1:]==["finish"]:
        for tag in ("r2_unmoved500","r2_compensated100"):transform(tag)
    else:transform(sys.argv[1],*map(int,sys.argv[2:]))
