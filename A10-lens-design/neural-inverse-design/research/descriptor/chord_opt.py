"""DG29. Profile an image-band deficit through shape and glass changes.
The original reference objective and its independent recomputation are unchanged.
"""
from pathway import *
from chord import moments
HIGH=np.array([.68,.36])
class OptBundle(Bundle):
    def __init__(self,L,e,pivot,sign):
        super().__init__(L,e,pivot,sign)
        self.L=L
        self.extra=L.active and L.strength>0.
        if self.extra:
            require(L.beta>0.,'polychromatic centering')
            self.M=moments(e,L.f,5,L.n,L.n,L.midpoint)
            self.scale=1./(self.M.poly_scale*np.sqrt(L.beta))
            self.width=len(self.scale)
    def work(self,z,grad=False,pencil=False,probe=False):
        y,h,G,t=super().work(z,grad,pencil,probe)
        if not probe and self.extra:
            p=y[self.width:2*self.width]*self.scale[:,None]
            M,J=self.L.estimate(self.M,p,grad)
            a=np.zeros((M.size,y.shape[1]))
            gap=self.L.target-M
            a[:,0]=np.maximum(0.,gap.ravel())
            if grad:a[:,1:]=-J.reshape(M.size,-1)*(gap.ravel()>0.)[:,None]
            y=np.vstack([y,a*self.L.strength])
        return y,h,G,t
class Opt(Image):
    def __init__(self,*args,strength=.008,target=HIGH,n=6,midpoint=False,**kw):
        super().__init__(*args,**kw)
        self.engine=OptBundle
        self.strength=strength;self.target=np.asarray(target);self.n=n
        self.midpoint=midpoint;self.observer=self;self.active=False
        self.images=[]
    def estimate(self,M,x,grad):return M.evaluate(x,grad)
    def capture(self,k,y):self.images.append(y)
    def score(self,z,g,which='7b',rim=9,tag='candidate'):
        e=samples(which,rim)
        self.images=[]
        v=super().score(z,g,which,rim,tag)
        if v is None:return None
        model=moments(e,self.f,5,self.n,self.n,self.midpoint)
        pos=np.stack(self.images)[:,:e.main]
        x=e.polychromatic(pos)[0]/model.poly_scale[:,None]
        est=self.estimate(model,x,False)[0]
        v['forecast_mtf']=est
        delta=np.maximum(0.,self.target-est)
        penalty=self.strength**2*np.sum(delta*delta)
        v['selected']+=penalty
        self.log[-1].update(pred_mtf=est,deficit=penalty)
        return v
    def data(self):
        v=super().data()
        v.update(strength=self.strength,target=self.target,n=self.n,midpoint=self.midpoint)
        return v
def fit(z,f,guard,cap=Cap(61000,41000,2.),beta=.07,lat=.3,shop=FULL,config=None,strength=.008,
        target=HIGH,midpoint=False,n=6,batch=5,hold=2,firstn=26,steps=20,after=5,
        strategy='elastic',begin='projection',which='5c',screen='4a',weights=WEIGHTS,trial=None,ledger=Opt):
    L=ledger(cap,guard,f=f,beta=beta,lat=lat,shop=shop,strength=strength,target=target,midpoint=midpoint,n=n)
    a,v,start=phase(L,z,**(config or {}))
    if v is not None:
        L.active=begin=='projection'
        if trial is not None:trial(L,v)
        else:
            race(L,v,strategy=strategy,batch=batch,which=which,firstn=firstn,steps=steps,after=after,
                 screen=screen,hold=hold,weights=weights,finish=False)
        L.active=True
        if L.best is not None and L.available(1000,500):
            try_one(L,L.best['z'],L.best['ids'],34,'7b',9,.0008,True,'polish')
    x=L.finish()
    x.update(start=z,config=config,recovered=start,relaxed=a,lifted=v,method=strategy,begin=begin,batch=batch)
    return x
def pilot():
    root=DATA/'DG29';guard=Guard(root)
    z,_=templ((1,-1),True)
    cases=list(product([SHOP,EASY,FULL,None],[.12,.45],[0.,.003,.008,.016],['projection','polish']))
    for i,(shop,lat,k,b) in enumerate(cases):
        p=root/f'trial_{i}.json'
        if p.exists():continue
        t=fit(z,CODE_F,guard,lat=lat,shop=shop,config=dict(initial=None,lsteps=0),
              strength=k,begin=b)
        save(p,t);show(i,t);guard.tick(i+1,len(cases))
    export(root)
if __name__=='__main__':pilot()
