"""Continuation from full four-mode solutions. Exact root checks in the
original equations, screening on the real glass and common sensor.
"""
from d5_sigma import *
import d5_sigma as sig
def guesses(d,L,ids,method):
    n=L[:,0,1];N=d['L'][0,1];m=L[:,1,1]
    P=front(d,L,ids,method)
    c1,c2,t=P.T
    x=-(n-1.)*c1;h=1.+t*x
    return x,x+h*(n-1.)*c2
def solve0(d,L,ids,shape,goal,nom,kind):
    x,u=guesses(d,L,ids,shape)
    return solve_sigma(L,x,u,goal,method=kind,steps=3)
def request_ok(kind,err,Y,nom,goal,real,y):
    return np.max(abs(real-goal)/(1.+abs(goal)),axis=1)
def grid(d,I,ids,method,group,cap,slot=-1):
    shape,kind,*mode=method.split('|')
    if kind=='baseline' or kind.startswith('back'):
        return rank.grid(d,I,ids,method.replace('back:',''),group,cap,slot)
    L=G[I];f=d['f']
    with np.errstate(all='ignore'):
        goal,nom=targets(d,mode[0]if mode else 'match')
        i,j,Y,t,err=solve0(d,L,ids,shape,goal,nom,kind)
        ok=viable(Y,I[i],f)&np.isfinite(Y).all(1)
        sel=np.where(ok)[0];ix=i[sel]
        X=recover(Y[sel],I[ix],f)
        h=mono(X,I[ix]);y=spectral_matrices(X,L[ix])[1]
        test=request_ok(kind,err[sel],Y[sel],nom,goal,h,y)
        keep0=(test<1.e-6)&np.isfinite(test)
    X=X[keep0];sel=sel[keep0];ix=ix[keep0]
    slotv=np.where(X[:,0]>=0.,10,0).astype(np.int32)if slot<0 else np.full(len(ix),slot,np.int32)
    R=assess0(X,I[ix],slotv,2,4);alive=R[:,0]<1.e8
    stats=np.array([len(I),len(i),sum(ok),sum(np.bincount(i[ok],minlength=len(I))>1),len(X),alive.sum(),
         sum(alive&(R[:,2]>-1.e-7)),sum(R[:,0]<.005),sum(alive&(R[:,1]<.0043))],int)
    meta=np.column_stack([ids[ix],Y[sel,3:5],j[sel],test[keep0],t[sel],err[sel],Y[sel,9],Y[sel,0]])
    return keep((X,I[ix],slotv,np.full(len(ix),group),R,meta),cap),stats
def run(tag='d5_ringA',keys='d5_bestApex,mix2',sample='14000',cap='60',seed='19721',
        methods='fixed|baseline,fixed|back:ast,fixed|sigma,power|sigma,power|t,prism|sigma,height|sigma,lens|sigma,color|sigma,pert982|sigma,power|sigma|cal0.1,power|sigma|cal',
        slot='-1',exclude='1',order='0'):
    prev=charts.grid
    try:
        charts.grid=grid
        charts.run(tag,keys,sample,cap,seed,methods,slot,exclude,order)
    finally:charts.grid=prev
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
