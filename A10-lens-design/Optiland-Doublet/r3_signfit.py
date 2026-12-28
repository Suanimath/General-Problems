"""Paired continuation of the alternative Seidel inertia class.
Use the 41 starts identified by the sign of the actual surface weights.
The reference and constrained solve reuse the unmodified GPU update.
"""
from r2_extended import extend
extend()
from gpu import cp,grids,optimize,source
from base import G,names,V,grid,measure
from r3_compact import final_check,FIXED_F
import numpy as np
from duty import pace
from types import FunctionType
from pathlib import Path
import json,time,sys

EXTRA=r'''
  if (!front && !back && !bond && slot==0) {
    double x=(1.-n[1][1])*c[0]*efl;
    double a=1.+d[0]*x/(n[1][1]*efl);
    double y=x+(n[1][1]-1.)*a*c[1]*efl;
    double b=a+d[1]*y/efl;
    double z=y-(n[1][3]-1.)*b*c[2]*efl;
    double delta=z/(n[1][3]*n[1][3]);
    out[M+15]=(.001-x)*.06;
    out[M+16]=(.001+fmax(-1.,y)-delta)*.02;
  }
'''


def bounded():
    # In the first-sphere case these two slots are ordinarily inactive
    # (floating air-stop separation). Duplicating only the module reference
    # leaves the reference and all other imported modules untouched.
    key='  return M+17;'
    assert source.count(key)==1
    mod=cp.RawModule(code=source.replace(key,EXTRA+key),options=('--std=c++17',))
    def local(f,**kw):return FunctionType(f.__code__,dict(f.__globals__,**kw),f.__name__,f.__defaults__)
    g=local(grids,mod=mod)
    return local(optimize,grids=g),g


def jumps(z,i):
    f=100.+z[:,8];n,m=G[i,1].T
    c=z[:,:3].T*f/100.
    x=(1.-n)*c[0]
    a=1.+x*z[:,3]*10./(n*f)
    y=x+(n-1.)*a*c[1]
    b=a+y*z[:,4]*10./f
    w=y-(m-1.)*b*c[2]
    return np.stack((x/n**2,y-x/n**2,w/m**2-y,-1.-w/m**2),axis=1)


def run(tag='r3sign',input='r3g6full'):
    s=np.load('models/'+input+'_seeds.npz')
    loc=np.flatnonzero(s['rows'][:,23]==5)
    z,i,sl=[s[k][loc]for k in ('z','i','s')]
    assert len(z)>0 and np.all(sl==0)and np.all(V[i[:,0]]>V[i[:,1]])
    sign=np.array([1.,-1.,1.,-1.])
    start=jumps(z,i)
    assert np.min(start*sign)>0.
    opt,fn=bounded()
    args=cp.asarray(z),cp.asarray(G[i]),cp.asarray(sl)
    a,b=grids(*args,12,0.)[:,0].get(),fn(*args,12,0.)[:,0].get()
    h=np.max(abs(a[:,:-2]-b[:,:-2]))
    # The two lower bounds are on x and on min(delta2, -delta3).
    check=np.column_stack(((.001-start[:,0]*G[i[:,0],1]**2)*.06,
                             (.001-np.minimum(start[:,2],-start[:,3]))*.02))
    traced=~np.all(a==1.,axis=1)
    print('preflight',h,'transmitted',traced.sum(),'constraint error',np.max(abs(b[traced,-2:]-check[traced])))
    assert h<1.e-10 and np.max(abs(b[traced,-2:]-check[traced]))<1.e-10
    assert np.all(b[~traced]==1.)
    stages=[(12,.066,25),(8,.26,17),(1,.94,26),(9,2.1,19),(2,5.,30),(3,9.,19)]
    out=[];desc=[]
    for method,solver in [('free',optimize),('restricted',opt)]:
        tic=time.monotonic();u=z.copy();history=[]
        for k,penalty,iters in stages:
            u=solver(u,i,sl,[(k,penalty,iters)],eps=.000003)
            jmp=jumps(u,i)
            history.append(int(np.sum(np.all(jmp*sign>0.,axis=1))))
        y,r,v=final_check(u,i,sl)
        jmp=jumps(y,i)
        keep=np.all(jmp*sign>0.,axis=1)
        good=(v<=0.)&(r<900.)
        ids=np.flatnonzero(good&(keep if method=='restricted'else True))
        best=int(ids[np.argmin(r[ids])])if len(ids)else None
        desc.append(dict(label=method,steps=stages,kept_per_stage=history,count=len(loc),
                  eligible_native=int(np.sum(good)),eligible_same_sign=int(np.sum(good&keep)),
                  best=best,minimum=float(r[best])if best is not None else None,elapsed=time.monotonic()-tic))
        out.append([y,r,v,jmp])
        print(method,desc[-1])
    x,r,v,D=map(np.stack,zip(*out))
    np.savez_compressed('models/'+tag+'.npz',z=x,rms=r,v=v,delta=D,i=i,s=sl,start=loc)
    Path('runs/'+tag+'.json').write_text(json.dumps(desc,indent=2)+'\n')


if __name__=='__main__':run(*sys.argv[1:])
