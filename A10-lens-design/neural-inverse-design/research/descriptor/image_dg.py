"""DG20. Profile the actual three color centroids in the shared plane."""
from path_dg import *
def lateral(centers):
    return centers-centers.mean(axis=1,keepdims=True)
class Image(Bench):
    def __init__(self,*args,lat=0.,**kwargs):
        super().__init__(*args,**kwargs);self.lat=lat
    def supplement(self,main,Y,e):
        if self.lat<=0:return main
        # Sagittal centroids vanish exactly under reflection.
        C=np.stack([np.einsum('i,kij->kj',e.weights[e.idx==j],Y[:,3:,1,:][:,e.idx==j]) for j in (1,2)])
        return np.vstack([main,lateral(C).reshape(6,-1)*np.sqrt(self.lat/9.)])
    def take(self,r):
        if r is None:return False
        mu=np.asarray(r['centroid'])[:,:,1]
        r['selected']+=self.lat/9.*np.sum(lateral(mu)**2)
        return super().take(r)
    def data(self):
        t=super().data();t.update(lat=self.lat)
        return t
def image(z,f,guard,cap=Cap(88000,60000,4.),beta=.07,lat=.6,shop=None,start_beta=.02,
          start_lat=0.,alpha=0.,method='elastic',steps=75,lsteps=28,first='6b',rounds=6,
          firstn=40,iterations=25,unlock=RELAX,scale=.5,weights=WEIGHTS,commit=None):
    L=Image(cap,guard,f=f,free=True,beta=start_beta,lat=start_lat,cylinder=True,shop=shop)
    a=initialize(L,z,steps=steps,unlock=unlock,scale=scale,which=first)
    v=a
    if a is not None and alpha>0:
        v=lift_local(L,a,alpha*1.e-6,steps=lsteps,which=first,mu=.0015,scale=scale)
    L.beta=beta;L.lat=lat
    if commit is None:
        strategy(L,v,method=method,rounds=rounds,steps=iterations,firstn=firstn,weights=weights)
    else:commit(L,v)
    out=L.finish()
    out.update(start=z,relaxed=a,lifted=v,alpha=alpha,unlock=unlock,first=first,method=method,
               start_beta=start_beta,start_lat=start_lat)
    return out
MILD=(1.,.58,.0178)
FULL=(1.6,.65,.0178)
def pilot():
    root=DATA/'DG20';guard=Guard(root)
    cases=list(product([None,LOOSE,MILD,MID,FULL,SHOP],[.25,.7,2.,6.],[(0.,0.),(0.,.08),(.2,0.),(1.,0.)]))
    z,_=templ((1,-1),True)
    for i,(shop,w,(t,alpha)) in enumerate(cases):
        p=root/f'trial_{i}.json'
        if p.exists():continue
        x=image(z,CODE_F,guard,shop=shop,lat=w,start_lat=t,alpha=alpha)
        save(p,x);guard.tick(i+1,len(cases));show(i,x)
    export(root)
if __name__=='__main__':pilot()
