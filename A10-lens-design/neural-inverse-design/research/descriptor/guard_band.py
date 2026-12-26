"""DG34. Signed sagittal transfer at intermediate fields from a parity expansion.
Zero additional rays in fitting. Truth is computed independently on dense fields.
"""
from balance import *
FRACTIONS=(.0,.5,.7,.80,.85,.90,.95,1.)
def lagrange(x):
    a=np.array([0.,.7,-.7,1.,-1.])
    z=np.vander(a,N=5,increasing=True)
    return np.vander(np.asarray(x),N=5,increasing=True)@np.linalg.inv(z)
class Signed:
    def __init__(self,M,fields=FRACTIONS,line=0):
        self.C=lagrange(fields)
        self.n=int(np.sqrt(M.w.shape[-1]))
        self.fields=fields
        self.I=M.gather[[0,1,3],line]
        self.B=M.M[[0,1,3],line]
        self.w=3.*M.w[0,line]
    def flip(self,A):
        return A.reshape(len(FREQUENCIES_LOCAL),self.n,self.n)[:,:,::-1].reshape(A.shape)
    def score(self,W,grad):
        phase=np.einsum('alni,ai->aln',self.B,W[:,0][self.I])
        U=np.stack([phase[0],phase[1],self.flip(phase[1]),phase[2],self.flip(phase[2])])
        angle=np.einsum('ja,aln->jln',self.C,U)
        A=np.sum(self.w*np.cos(angle),axis=2)
        if not grad:return A,None
        # Keep the field axis for separate residuals, not one summed merit.
        D=(-self.w*np.sin(angle))[:,None]*self.C[:,:,None,None]
        E=np.stack([D[:,0],D[:,1]+D[:,2].reshape(-1,2,self.n,self.n)[:,:,:,::-1].reshape(D[:,2].shape),
                    D[:,3]+D[:,4].reshape(-1,2,self.n,self.n)[:,:,:,::-1].reshape(D[:,4].shape)],axis=1)
        B=np.einsum('jaln,alni->jali',E,self.B)
        return A,np.einsum('jali,aik->jlk',B,W[:,1:][self.I])
FREQUENCIES_LOCAL=(50.,100.)
@lru_cache(maxsize=64)
def signed(M,fields=FRACTIONS):
    return Signed(M,fields)
class Guarded(Balance):
    def __init__(self,*a,mono=.65,dgoal=(.40,.08),**kw):
        super().__init__(*a,**kw)
        self.mono=mono;self.dgoal=dgoal
        self.target=np.vstack([np.tile(self.target,(5,1)),mono*np.tile(dgoal,(len(FRACTIONS),1))])
    def estimate(self,M,x,grad):
        r,J=super().estimate(M,x,grad)
        v,G=signed(M).score(x,grad)
        return np.vstack([r,self.mono*v]),np.vstack([J,self.mono*G]) if grad else None
    def data(self):
        r=super().data();r.update(mono=self.mono,dgoal=self.dgoal);return r
def validate(root,guard):
    results=[]
    for i,t in enumerate(sorted((DATA/'DG32').glob('*_r32_104.json'))):
        row=read(t)
        z=point(read(DATA/row['src']/'candidates.json')[f"trial_{row['num']}"])[0]
        true=np.array([[v['real'][0][j][0] for j in (0,2)]for v in row['data']])
        fields=tuple(np.asarray(row['angles'])/14.)
        e=samples('5c',5);M=moments(e,CODE_F,5,8,8)
        v=e.polychromatic(e.real(z,True)[0])[0]/M.poly_scale[:,None]
        S=signed(M,fields)
        est,J=S.score(v,True)
        rng=np.random.default_rng([26122634,i]);r=rng.normal(size=37)
        r=r/(1000.*max(abs(v[:,1:]@r)))
        h=1.e-5;d=v[:,1:]@r
        D=(S.score((v[:,0]+d*h)[:,None],False)[0]-S.score((v[:,0]-d*h)[:,None],False)[0])/(2*h)
        err=np.max(abs(D-J@r));require(err<1.e-7,'field derivative')
        results.append(dict(source=t.stem,true=true,est=est,fd=err,max_abs=np.max(abs(true-est)),
                   worst_difference=np.abs(np.min(est,axis=0)-np.min(true,axis=0))))
        guard.tick(i+1,16)
    save(root/'validation.json',results)
    print('signed errors',np.round([x['max_abs'] for x in results],4),max(x['fd']for x in results))
def pilot():
    root=DATA/'DG34';guard=Guard(root)
    validate(root,guard)
    z,_=templ((1,-1),True)
    params=list(product([FULL,EASY,SHOP,MILD],['late','bound'],[.3,.85,1.6,3.],[.005,.012]))
    for j,(shop,stage,mono,strength) in enumerate(params):
        p=root/f'trial_{j}.json'
        if p.exists():continue
        x=balanced(z,CODE_F,guard,shop=shop,stage=stage,spread=1.0,strength=strength,
                   ledger=partial(Guarded,mono=mono))
        save(p,x);show(j,x);guard.tick(j+1,len(params))
    export(root)
if __name__=='__main__':pilot()
