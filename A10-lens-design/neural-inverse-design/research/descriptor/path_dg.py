"""DG18. Homotopy from the public prescription with no stored glass seed."""
from lift import *
MID=(1.,.5,.0148)
LOOSE=(.6,.4,.0178)
def homotopy(z,f,guard,cap=Cap(96000,65000,8.),beta=.095,shop=None,alpha=.08,
             w=(1.,1.,1.),unlock=RELAX,steps=75,lsteps=33,rounds=6,iterations=26,
             firstn=40,scale=.5,first='6b',method='elastic',intro=None,commit=None):
    L=Bench(cap,guard,f=f,free=True,beta=beta if intro is None else intro,cylinder=True,shop=shop)
    a=initialize(L,z,steps=steps,unlock=unlock,scale=scale,which=first)
    v=a
    if a is not None and alpha>0:
        v=lift_local(L,a,alpha*1.e-6,w,steps=lsteps,which=first,mu=.0015,scale=scale)
    L.beta=beta
    if commit is None:
        strategy(L,v,method=method,rounds=rounds,steps=iterations,firstn=firstn)
    else:
        commit(L,v)
    out=L.finish()
    out.update(start=z,relaxed=a,lifted=v,w=w,alpha=alpha,unlock=unlock,first=first,method=method,intro=intro)
    return out
def test():
    root=DATA/'DG18';guard=Guard(root)
    cases=list(product([None,LOOSE,MID,SHOP],[.015,.095,.22],[(None,0.),(None,.08),(.015,.065),(.015,.08),(.015,.095),(.035,.12)]))
    z,_=templ((1,-1),True)
    for j,(shop,beta,(intro,a)) in enumerate(cases):
        p=root/f'trial_{j}.json'
        if p.exists():continue
        x=homotopy(z,CODE_F,guard,beta=beta,shop=shop,alpha=a,intro=intro)
        save(p,x);guard.tick(j+1,len(cases));show(j,x)
    export(root)
if __name__=='__main__':test()
