"""Project the polychromatic spot into orthogonal finite-ray defocus
and astigmatism contrasts. The gauges are fixed in each proposal model.
The same common-plane, common-colour-centroid objective is used on replay.
"""
from r5_decode import *
from scipy.linalg import solve_triangular
from p4_lock import RawSlice,load_root
import p4_correl as prev
import json

class Modes:
    def __init__(self,F,R,full=5):
        self.N=F.N
        self.root=np.sqrt(F.nodes[:,2])
        self.length=full
        self.scale=F.S[44]*.05*1000.
        assert abs(self.root@self.root-1.)<1.e-12 and self.scale>0
        # x is odd under x -> -x. The ray program evaluates the right
        # half disk only, so its *full* x centroid is identically zero.
        self.U=self.remove(self.view(R[25]/self.scale))[0]
        self.a=np.sum(self.U**2,axis=-2)
        assert self.a.min()>1.e-10
        t=self.U/self.a[...,None,:]
        self.sign=np.array([1.,-1.])
        # Exact directional and F-C contrasts at fixed U.
        self.strip=t*self.sign
        self.L2=np.sum(1./self.a,axis=-1)
        self.normal=np.sqrt(self.L2[:,0]+self.L2[:,2])
        self.h=self.strip*np.array([1.,0.,-1.])[None,:,None,None]/self.normal[:,None,None,None]
        self.A=self.strip/np.sqrt(self.L2[:,:,None,None])
        assert np.max(abs(np.sum(self.h*self.h,axis=(1,2,3))-1.))<1.e-10
    def view(self,r):
        r=np.asarray(r);N=self.N
        return r.reshape(*r.shape[:-1],5,6*N+1)[...,:6*N].reshape(*r.shape[:-1],5,3,N,2)
    def remove(self,r):
        C=np.einsum('...n,n->...',r[...,1],self.root)
        u=r.copy();u[...,1]-=C[...,None]*self.root
        return u,C
    def decompose(self,r):
        raw=self.view(r);D,C=self.remove(raw)
        z=np.sum(D**2,axis=(1,2,3));a=self.a
        b=np.sum(D*self.U,axis=2)
        T=(b*b/a).sum((1,2))
        L=((b.sum(2)**2)/a.sum(2)).sum(1)
        H=(b.sum((1,2))**2)/a.sum((1,2))
        terms=np.stack((z-T,T-L,L-H,H,np.sum(C*C,1)),axis=1)
        shift=-b/a
        d=shift[:,:,0]-shift[:,:,1]
        AF=d[:,0]-d[:,2]
        c=np.sum(self.h*raw,axis=(1,2,3))
        assert np.max(abs(AF+c*self.normal))<2.e-8
        assert np.max(abs(terms.sum(1)-np.sum(raw*raw,axis=(1,2,3))))<1.e-9
        assert np.min(terms)>-2.e-10 and np.min(terms[:,1]-c*c)>-2.e-10
        return dict(score=float(terms.sum()/625),shifts=shift.tolist(),astig=d.tolist(),contrast=AF.tolist(),
            energy=terms.tolist(),mean=terms.sum(0).tolist(),fraction=(terms.sum(0)/terms.sum()).tolist(),
            directed=(c*c).tolist(),directed_fraction=float(c@c/terms.sum()),rms=np.sqrt(5.*terms.sum(1)).tolist())
    def extra(self,rows,kind='fc',start=2):
        # Project rows of the linearized model, keeping the optical
        # directions fixed. This is not a derivative of a refocused merit.
        view=self.view(rows);u,c=self.remove(view)
        if kind=='fc':
            R=np.einsum('rfknc,fknc->rf',u,self.h)
        elif kind=='all':
            R=np.einsum('rfknc,fknc->rfk',u,self.A)
        elif kind=='perp':
            b=np.einsum('rfknc,fknc->rfkc',u,self.U)
            R=u-self.U*(b/self.a)[...,None,:]
        elif kind=='centroid':R=c
        else:raise ValueError(kind)
        return R[:,start:].reshape(len(rows),-1)
def validate(tag='r5_modes',key='f4n1'):
    from f4_kkt import grid
    a,I,c=qc.baseline(key)
    records=[]
    for n,m in [(5,12),(8,22),(16,64),(32,128)]:
        from q4_cpu import CPU
        F=CPU(c,7,np.vstack((np.zeros((1,3)),grid(n,m,True),[[0.,1.,0.],[0.,-1.,0.]])))
        R,C=F(a,26,5)
        model=Modes(F,R);result=model.decompose(R[0])
        u=np.zeros_like(a);u[24]=1000./model.scale
        # Rebuild rays a full mm further down the same bundle.
        before=R[0].copy()
        z=F(a+u,1,5)[0][0]-before
        est=model.remove(model.view(z/1000.))[0]
        residual=float(np.max(abs(est-model.U)))
        assert residual<1.e-10
        result.update(grid=[n,m],ray_derivative=residual,scale=float(model.scale))
        print(n,m,result['score'],np.round(result['fraction'],7),np.round(result['contrast'],5),result['directed_fraction'],residual,flush=True)
        records.append(result)
    assert abs(records[-1]['score']-qc.read('models/'+key+'.report.json')['score'])<1.e-12
    qc.save('runs/'+tag+'.json',dict(key=key,kinds=['residual','direction','colour','focus','lateral'],rows=records))
def model(x,I,lam=4.e-5,eta=8.,k=7,policy='local',boost=()):
    v=pr.raw(x)
    sl=RawSlice(x,pr.product,k=k,lam=lam)
    F=pr.rays(k)
    R,C=F(x,44,5)
    mode=Modes(F,R);info=mode.decompose(R[0])
    g=np.flatnonzero(sl.s[:40]<1.e-5)
    if policy=='dual':g=np.flatnonzero(sl.mu[:40]>1.e-7)
    if policy=='loose':g=np.flatnonzero(sl.s[:40]<1.e-6)
    assert np.array_equal(sl.col,qc.free)
    t=np.sqrt(lam)*qc.metric[sl.col]
    base=np.vstack([sl.J,sl.r])
    stacks=[base,np.vstack((eta*sl.Q[g].T,eta*sl.s[g])),np.vstack((np.diag(t),np.zeros(len(t))))]
    for kind,w,start in boost:
        rows=mode.extra(base,kind,start)
        stacks.append(np.sqrt(w)*rows)
    M=np.hstack(stacks).T
    nf=len(sl.col)-18
    R=np.linalg.qr(M,mode='r')
    G=solve_triangular(R[:nf,:nf],-R[:nf,nf:])
    m=R[nf:,nf:];Q=m.T@m
    D=M@np.vstack([G,np.eye(19)])
    err=float(np.max(abs(Q-D.T@D))/(1.+np.max(abs(Q))))
    assert err<1.e-8
    out=dict(x=x.copy(),v=v,ids=I,Q=Q,N=G,active=np.isin(np.arange(40),g),merit=sl.r@sl.r,
                errors=err,eta=eta,lam=lam,col=sl.col)
    return out,info
def create(tag='r5_models',roots='f4n1,f4c,p4Long:0,p4Long:1,p4Long:2,p4Long:3,p4Long:5,p4Long:7,p4Long:10,p4nAfter:0,p4nAfter:4,p4nAfter:19'):
    settings=[(.00026,17.,'local'),(.0012,4.,'loose'),(.00004,8.,'local')]
    methods={'base':(),'fc':(('fc',2.,2),),'direction':(('all',1.5,2),('perp',.22,3)),
            'balanced':(('fc',1.,2),('perp',.35,3),('centroid',.15,1))}
    rows=[];meta=[];info=[];delta=[]
    for key in roots.split(','):
        x,I=load_root(key)
        for lam,eta,policy in settings:
            for name,b in methods.items():
                r,u=model(x,I,lam,eta,7,policy,b)
                if name=='base':
                    orig=prev.response(key,lam,eta,7,policy)
                    d=float(np.max(abs(orig['Q']-r['Q'])))
                    assert d<1.e-9
                    delta.append(d)
                rows.append(r);meta.append((key,name));info.append(u)
        print(key,len(rows),info[-1]['score'],info[-1]['contrast'][-1],flush=True)
    values={k:np.array([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed('models/'+tag+'.npz',**values,meta=meta,glasspoints=pr.V[qc.catalogue],library=qc.catalogue)
    qc.save('runs/'+tag+'.json',dict(roots=roots,settings=settings,methods=methods,labels=meta,rows=info,base_delta=delta))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
