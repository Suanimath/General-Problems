"""DG14. Start at the public template, bundle all costs including the relaxed fit."""
from coupled import *
from argparse import ArgumentParser
RELAX=(3,6,8,9)
SHOP=(1.6,.65,.0098)
WEIGHTS=[(.00035,.0002),(.00018,.00015),(.0005,.00035),(.00024,.0003),
         (.00014,.00009),(.00032,.0001),(.0006,.0002),(.00022,.00016)]
def quality(v,shop):
    if v is None:return False
    if not shop:return True
    center,edge,dist=shop;z=v['z']
    if center and min(z[DI[GLASS]])<center-.02:return False
    g,_,_=common_clearance(z,np.array(v['heights'])[:,None],False,0.)
    if edge and min(min(np.array(v['gaps'])[GLASS]),min(g[GLASS]))<edge-.02:return False
    if dist:
        ff=np.tan(np.deg2rad([9.8,14.]))*v['efl']
        if max(abs(v['chief'][0,1:,1]/ff-1.))>dist+.0002:return False
    return True
class Bench(Ledger):
    def __init__(self,*args,shop=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.shop=shop
    def take(self,row):
        if not quality(row,self.shop):return False
        return super().take(row)
    def data(self):
        x=super().data();x['shop']=self.shop;return x

def initialize(L,z,steps=105,unlock=RELAX,which='6b',mu=.006,scale=.5,corr=True):
    out=run_local(L,z,steps,which,relaxed=True,unlock=unlock,mu=mu,correction=corr,
                  material_scale=scale,tag='relax')
    if not out or 'z' not in out:return None
    z=out['z']
    v=snap(z,L)
    if max(abs(z-v))>1.e-8:
        t=run_local(L,v,22,which,relaxed=True,mu=.0015,correction=corr,material_scale=scale,tag='sign')
        if t and 'z' in t:v=t['z']
    return v
def try_one(L,start,g,n=32,which='6b',rim=5,mu=.0025,corr=True,tag='material'):
    a=run_local(L,start,n,which,rim,mu=mu,correction=corr,tag=tag)
    if not a or 'z' not in a:return False
    return L.take(L.score(a['z'],g))
def strategy(L,v,method='elastic',steps=30,rounds=26,weights=WEIGHTS,which='6b',corr=True,
             keep=1,mu=.0025,pad=5400,firstn=50):
    """Follow a single improving trajectory. Charge every proposal and real fit."""
    if v is None:return
    seen=set();C=None
    for i in range(rounds):
        if not L.available(pad+800,900):break
        known=L.best is not None
        g=L.best['ids'] if known else None
        z=L.best['z'] if known else v
        if C is None:C=local_model(L,z,which)
        if C is None:break
        d,t=weights[i%len(weights)]
        choice=method if known or method!='single' else 'elastic'
        rows=prices(L,C,seen,d,t,g,how=choice,keep=keep,k=6)
        for row in rows:
            ids=row['ids'];seen.add(key(ids))
            if try_one(L,row['z'],ids,steps if known else firstn,which,mu=mu,corr=corr):
                C=None;break
    if L.best is not None and L.available(1000,550):
        try_one(L,L.best['z'],L.best['ids'],50,'7b',9,.0006,corr,'polish')
def standard(z,f,guard,cap=Cap(),beta=.055,shop=None,unlock=RELAX,steps=105,scale=.5,
             method='elastic',which='6b',iterations=30,**kw):
    L=Bench(cap,guard,f=f,free=True,beta=beta,cylinder=True,shop=shop)
    v=initialize(L,z,steps=steps,unlock=unlock,scale=scale,which=which)
    strategy(L,v,method=method,steps=iterations,which=which,**kw)
    x=L.finish();x.update(start=z,relaxed=v,method=method,unlock=unlock,scale=scale,which=which)
    return x

def compare():
    root=DATA/'DG14';guard=Guard(root)
    setups=[(RELAX,.5,.055),((3,6),.5,.055),((),.5,.055),
            (RELAX,.25,.055),(RELAX,1.,.055),(RELAX,.5,.15),(RELAX,.5,.015)]
    for j,(shop,sign) in enumerate(product([None,SHOP],[(1,-1),(-1,1),(1,1),(-1,-1)])):
        z,_=templ(sign,True)
        for k,(unlock,scale,beta) in enumerate(setups):
            i=j*len(setups)+k;p=root/f'trial_{i}.json'
            if p.exists():continue
            out=standard(z,CODE_F,guard,Cap(115000,74000),beta,shop,unlock,scale=scale)
            out.update(sign=sign)
            save(p,out);show(i,out)
            guard.tick(i+1,len(setups)*8)
    export(root)
if __name__=='__main__':compare()
