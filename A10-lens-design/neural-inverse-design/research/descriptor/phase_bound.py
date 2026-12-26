"""DG31. Partition the pupil and form a lower bound on the *model* OTF.
The bound is nonperiodic beyond a phase cap. No replacement of the final audit.
"""
from chord_opt import *
from functools import partial
def bound(M,W,deriv=True,parts=2,cap=2.1):
    # sin(q)/q is positive and decreasing on [0,pi].
    require(0.<cap<=np.pi,'valid phase cap')
    data=W[:,0][M.gather]
    theta=np.einsum('pklni,pki->pkln',M.M,data)
    mass=M.w.sum(axis=(1,3),keepdims=True)
    psi=((M.w*theta).sum(axis=(1,3),keepdims=True)/mass)*M.polar
    delta=theta-psi
    n=int(np.sqrt(theta.shape[-1]))
    require(n*n==theta.shape[-1] and (parts==0 or n%parts==0),'square rule')
    if parts:
        shape=(5,3,2,parts,n//parts,parts,n//parts)
        dims=(4,6)
    else:shape=theta.shape;dims=(1,3)
    T=M.w.reshape(shape).sum(axis=dims,keepdims=True)
    variance=(M.w*delta**2).reshape(shape).sum(axis=dims,keepdims=True)/T
    s=np.minimum(np.sqrt(variance),cap)
    slope=np.sinc(s/np.pi)
    # Exact cosine below cap. Beyond it use its affine tangent in phase squared.
    phi=np.cos(s)-.5*slope*(variance-s**2)
    v=(T*phi).sum(axis=tuple(k for k in range(len(shape)) if k not in (0,2)))
    if not deriv:return v,None
    g=-((M.w*delta).reshape(shape)*slope).reshape(delta.shape)
    h=g-M.polar*M.w*(g.sum(axis=(1,3),keepdims=True)/mass)
    U=np.einsum('pkln,pklni->plki',h,M.M)
    return v,np.einsum('plki,pkij->plj',U,W[:,1:][M.gather])
class Lower(Opt):
    def __init__(self,*a,parts=2,phase_cap=2.1,**kw):
        super().__init__(*a,**kw)
        self.parts=parts;self.phase_cap=phase_cap
    def estimate(self,M,x,grad):return bound(M,x,grad,self.parts,self.phase_cap)
    def data(self):
        x=super().data();x.update(parts=self.parts,phase_cap=self.phase_cap)
        return x
def verify(root,guard):
    tests=[]
    rng=np.random.default_rng(26122631)
    for j in range(24):
        z=np.array(read(DATA/f'DG29/trial_{j}.json')['full_grid']['z'])
        e=samples(['4a','5c','7b'][j%3],5)
        m=moments(e,CODE_F,5,8,8)
        Y=e.real(z,True)[0];W=e.polychromatic(Y)[0]/m.poly_scale[:,None]
        for israndom in (False,True):
            T=W.copy()
            if israndom:T[:,0]+=rng.normal(size=len(T))*.01
            true=m.evaluate(T)[0];old=None
            for parts in (0,1,2,4,8):
                v,G=bound(m,T,True,parts)
                diff=max(0.,np.max(v-true),0. if old is None else np.max(old-v))
                old=v
                q=rng.normal(size=37);q/=np.max(abs(T[:,1:]@q))*1.e3
                d=T[:,1:]@q;h=1.e-5
                fd=(bound(m,(T[:,0]+h*d)[:,None],False,parts)[0]-
                    bound(m,(T[:,0]-h*d)[:,None],False,parts)[0])/(2*h)
                err=np.max(abs(fd-G@q))/max(1.,np.max(abs(G@q)))
                require(diff<1.e-11 and err<2.e-6,'bound error')
                tests.append(dict(n=j,random=israndom,parts=parts,fd=err,violation=diff,
                                  median_gap=float(np.median(true-v))))
        guard.tick(0,1)
    save(root/'bound.json',tests)
    print('checks',len(tests),'max',max(x['fd']for x in tests),max(x['violation']for x in tests))
def pilot():
    root=DATA/'DG31';guard=Guard(root)
    verify(root,guard)
    z,_=templ((1,-1),True)
    cases=list(product([SHOP,EASY,FULL,None],[0,1,2,4],[.002,.005,.010,.020]))
    for j,(shop,parts,k) in enumerate(cases):
        p=root/f'trial_{j}.json'
        if p.exists():continue
        target=([.64,.22] if parts==0 else [.66,.29] if parts==1 else [.675,.34])
        t=fit(z,CODE_F,guard,lat=.35,shop=shop,config=dict(initial=None,lsteps=0),
               n=8,strength=k,target=target,ledger=partial(Lower,parts=parts))
        save(p,t);show(j,t);guard.tick(j+1,len(cases))
    export(root)
if __name__=='__main__':pilot()
