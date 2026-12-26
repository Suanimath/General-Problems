"""DG33. Switch from a nonperiodic phase model to complex modulation near a solution.
All trial prescriptions are ranked with one fixed merit over the original three fields.
"""
from phase_bound import *
class BalanceBundle(OptBundle):
    def work(self,z,grad=False,pencil=False,probe=False):
        y,h,G,t=super().work(z,grad,pencil,probe)
        if self.extra and not probe and self.L.spread:
            # beta * P is the mean across three fields of their RMS^2.
            a=y[self.width:2*self.width].reshape(3,-1,2,y.shape[1])
            rows=np.zeros((3,y.shape[1]))
            for j in range(3):
                v=a[:,self.e.idx==j].reshape(-1,y.shape[1])
                r=np.linalg.norm(v[:,0])
                threshold=self.L.cutoff*np.sqrt(self.L.beta/3.)
                if r>threshold:
                    rows[j,0]=r-threshold
                    if grad:rows[j,1:]=v[:,0]@v[:,1:]/r
            y=np.vstack([y,rows*self.L.spread*np.sqrt(3./self.L.beta)])
        return y,h,G,t

class Balance(Lower):
    def __init__(self,*args,spread=.8,cutoff=.0036,**kw):
        super().__init__(*args,**kw)
        self.engine=BalanceBundle
        self.cutoff=cutoff;self.spread=spread
        self.bound_mode=False
    def estimate(self,M,x,grad):
        if self.bound_mode:return super().estimate(M,x,grad)
        return M.evaluate(x,grad)
    def score(self,z,g,which='7b',rim=9,tag='candidate'):
        flag=self.bound_mode
        self.bound_mode=False
        try:r=super().score(z,g,which,rim,tag)
        finally:self.bound_mode=flag
        if r is None:return None
        d=np.maximum(0.,np.array(r['poly_um'])*.001-self.cutoff)
        r['selected']+=self.spread**2*(d@d)
        return r
    def data(self):
        t=super().data();t.update(spread=self.spread,cutoff=self.cutoff)
        return t
def balanced(z,f,guard,cap=Cap(55000,36000,1.5),beta=.07,lat=.35,shop=FULL,config=None,strength=.007,
             target=HIGH,parts=1,n=8,spread=.8,cutoff=.0036,method='elastic',batch=5,hold=2,stage='bound',
             firstn=24,steps=18,after=6,which='5c',screen='4a',weights=WEIGHTS,action=None,ledger=Balance):
    L=ledger(cap,guard,f=f,beta=beta,lat=lat,shop=shop,strength=strength,target=target,parts=parts,n=n,
              spread=spread,cutoff=cutoff)
    a,v,start=phase(L,z,**(config or dict(initial=None,lsteps=0)))
    if v is not None:
        L.active=(stage!='late')
        L.bound_mode=(stage=='bound')
        if action is not None:action(L,v)
        else:
            race(L,v,strategy=method,batch=batch,which=which,firstn=firstn,steps=steps,after=after,
                 screen=screen,hold=hold,weights=weights,finish=False)
        L.active=True;L.bound_mode=False
        if L.best is not None and L.available(850,500):
            try_one(L,L.best['z'],L.best['ids'],32,'7b',9,.0008,True,'polish')
    x=L.finish()
    x.update(start=z,config=config,recovered=start,relaxed=a,lifted=v,method=method,stage=stage,batch=batch)
    return x
def pilot():
    root=DATA/'DG33';guard=Guard(root)
    z,_=templ((1,-1),True)
    cases=list(product([SHOP,EASY,FULL,MILD],['late','bound','exact'],[.0025,.008,.015],[.6,1.6]))
    for i,(shop,stage,w,b) in enumerate(cases):
        p=root/f'trial_{i}.json'
        if p.exists():continue
        t=balanced(z,CODE_F,guard,shop=shop,stage=stage,spread=b,strength=w)
        save(p,t);show(i,t);guard.tick(i+1,len(cases))
    export(root)
if __name__=='__main__':pilot()
