"""Discrete optical chords shooting out of a relaxed or physical anchor.
Compare constrained GN, the same model plus contact curvature, and a symmetric
directional update from the full dense pupil. No virtual state may be exported.
"""
from pathlib import Path
import argparse,time
from w6gpu import cp,save,pulse,getstate,read,ident,upload,get,unpack,NV,NZ
from w6morse import Morse,WPN,NDIM,sym,maximum,asym,host
from w6tree import Tree,META,SENS
from w6search import book,GREY
from w6audit import Engine
from w6fit import Fit
def mul(a,b):
    return cp.sum(a[:,:,None]*b[None,:,:],axis=1)
def audit(s):
    # Independent geometry/MTF code takes a 15-row numerical model.
    # For a relaxed anchor, this is solely a cross-check on propagation.
    # No catalog identity, mechanical eligibility or submission is inferred.
    m=Engine(True)
    p=cp.zeros(4+17*18,cp.float64);x=s[0]
    r=p[4:].reshape(17,18)[:15]
    h=cp.asarray([0,1,2,3,4,*range(6,16)],cp.int32)
    p[0]=15.;p[1]=5.;p[2]=2.*x[32]
    r[:,0]=1./x[h];r[:,1]=x[h+16];r[:,2]=x[32]
    z=cp.cumsum(r[:,1]);p[3]=z[-1];r[1:,3]=z[:-1]
    r[:,4]=((h&1)==0);r[:,5:8]=1.
    ix=cp.asarray([0,2,4,5,7,9,11,13],cp.int32)
    r[ix,5:8]=x[37:61].reshape(8,3);r[ix,8:11]=x[61:85].reshape(8,3)
    m.geometry(p,False,export=True)
    d=m.wave(256)
    return d[:12].copy(),m.fft_reports
def real_or_partial(engine,a,doc,s,g,labels):
    names=getstate(a.source).get('glass')
    if names is not None:
        Fit.check(None,s,[names],labels,g)
        doc.update(virtual=False,glass=names)
    else:
        names=[GREY if k in (0,2,7) else None for k in range(8)]
        doc.update(virtual=True,glass=names,mandatory=[2,4,5,6,7])
    err=cp.zeros(1,cp.int32)
    engine.K('railTest',(1,),1,s,g,labels.index(GREY),err)
    if err.item():raise ValueError('expected three real neutral filters')
class Rail(Morse):
    def __init__(self,a):
        super().__init__(a.profile,tuple(a.order),a.rim,('w6border.cuh','w6rail.cuh'))
    def grad(self,s,t,ref):
        err=cp.zeros(1,cp.int32)
        F,r,p,b=self.image(t,256,err,True)
        if ref is None:ref=r
        margin=cp.empty(24)
        self.K('wmDad',(1,),32,r,256,ref,margin)
        g,_,_=self.reverse(t,256,r,p,b,err)
        G=cp.empty(WPN)
        self.K('wmChain',(1,),128,s,t,g,G)
        pulse()
        if err.item() or not cp.all(cp.isfinite(G)).item():raise ArithmeticError('gradient ray failed')
        if not cp.all(margin>0.).item():raise ValueError('pixel lag breakpoint')
        return F,G,r,margin,g
    def setup(self,s,doc,a,labels,cat):
        real_or_partial(self,a,doc,s,cat,labels)
        d,fft=audit(s)
        F,G,ref,margin,raw=self.grad(s,s,None)
        doc.update(central=dict(score=get(F),gradient=get(G),raw_gradient=get(raw),lag_margin=get(margin)),
                   independent_wave=get(d),fft=fft,row_max_error=maximum(F-d[:9]))
        print('central',doc['virtual'],doc['row_max_error'],host(d),flush=True)
        if not cp.all(cp.abs(F-d[:9])<5.e-10).item():raise ValueError('independent wave mismatch')
        probe=cp.empty((NDIM,NV))
        self.K('wmProbes',(NDIM,),1,s,a.step,probe)
        A,active,B,mu,slack,grad=self.conditions(s,probe,a,doc,G)
        C,err=self.curvature(s,mu,slack,a.mech)
        r,_,f=self.evaluate(probe)
        gr=cp.empty((WPN,WPN));bad=cp.zeros(1,cp.int32)
        self.K('waGN',(WPN,WPN),128,r,f,a.step,gr,bad)
        pulse()
        if bad.item():raise ArithmeticError('invalid small pupil cross')
        doc.update(mechanical_step=maximum(err),mechanical_norm=maximum(C),gn=host(gr),contact_matrix=host(C))
        H=gr-C
        return (A,active,B,H,C,G,ref)
    def project(self,s,a,cat,A,active,B,H):
        # Complete only the free-geometry block of GN-C if necessary.
        # No change to the original optical data or Lagrange multipliers.
        T=mul(mul(B,H[:NZ,:NZ]),B.T)
        eig=self.eig(sym(T))
        low=cp.min(upload(eig['eigenvalues']))
        shift=cp.maximum(0.,a.minimum-low)
        H[:NZ,:NZ]+=shift*mul(B.T,B)
        R=self.projected(H,A,active,B,0.)
        mat=cp.asarray(R['response'],cp.float64)[:NZ,:]
        z,_=self.init([getstate(a.other)])
        valid=cp.zeros(len(cat),cp.int32);n=cp.zeros(1,cp.int32)
        self.K('waUnique',((len(cat)+127)//128,),128,cat,len(cat),valid,n)
        k=5*a.rank
        q=cp.zeros((k,48));ix=cp.empty(k,cp.int32);key=cp.empty(k)
        fail=cp.zeros(1,cp.int32)
        self.K('railBasis',(5,),128,s,z,cat,len(cat),a.rank,valid,q,ix,key,fail)
        pulse()
        if fail.item():raise ArithmeticError('basis rank')
        U=cp.concatenate((mul(q,mat.T),q),axis=1)
        L=cp.zeros_like(U);L[:,NZ:]=q
        r=maximum(mul(L,U.T)-cp.eye(k))
        t=maximum(mul(A[active],U.T))
        if not (r<2.e-10 and t<1.e-7):raise ArithmeticError(('lift',r,t))
        info=dict(basis=host(q),id=host(ix),index_semantics='-1 anchor chord, catalog index or n plus completion axis',
                measure=host(key),profile=host(U),orthogonal_error=r,tangent_error=t,
                geometry_shift=shift.item(),initial_min=low.item(),catalog_count=n.item(),initial=R['quality'])
        print('material basis',info['id'],r,t,info['geometry_shift'],flush=True)
        return U,L,info
    def stencil_lift(self,a,doc,U,s,ref,G,restart):
        n=2*len(U)
        z=cp.empty((n,NV));steps=cp.empty(len(U))
        self.K('railMove',(n,),1,s,U,a.delta,z,steps)
        records=doc['perturbations']=[]
        if restart:
            if not cp.all(cp.asarray(restart['profile']['profile'])==U).item():
                raise ValueError('incompatible directions')
            records.extend(restart['perturbations'])
        for j in range(len(records),n):
            F,g,_,r,_=self.grad(s,z[j:j+1],ref)
            records.append(dict(value=F[0].item(),grad=get(g),margin=cp.min(r).item()))
            if j%4==3 or j==n-1:
                print('column',j+1,n,records[-1]['margin'],flush=True)
                save(a.matrix,doc)
        jac=cp.asarray([v['grad'] for v in records])
        val=upload([v['value'] for v in records]);ds=(val[::2]-val[1::2])/(2.*steps)
        Y=(jac[::2]-jac[1::2])/(2.*steps[:,None])
        doc.update(steps=get(steps),value_slope=host(ds),slope_error=maximum(ds-cp.sum(U*G,axis=1)),
              lag_margin=cp.min(upload([v['margin'] for v in records])).item())
        return Y
def update(H,L,U,action):
    # Stored perturbations are rows, E = U (H_true-H_prior).
    E=action-mul(U,H)
    C=mul(L.T,E)
    R=mul(E,U.T)
    delta=C+C.T-mul(mul(L.T,sym(R)),L)
    out=H+delta
    r=mul(U,out)-action
    stats=dict(symmetric=asym(out),geometry_change=maximum(delta[:NZ,:NZ]),
        normalized_closure=maximum(r-.5*mul(R.T-R,L)),unfitted=maximum(r),
        old_error=maximum(E),directional_antisym=asym(R),size=maximum(delta))
    print('chord update',stats,flush=True)
    if not cp.all(cp.isfinite(out)).item() or stats['normalized_closure']>1.e-8:
        raise ArithmeticError(('symmetric closure',stats))
    return sym(out),stats

def learn(a):
    prev=read(a.matrix) if a.recover else None
    if prev:
        for k,v in vars(a).items():
            if k not in ('recover','learn_only') and prev['params'][k]!=v:raise ValueError(('choices',k))
        if prev.get('complete',False):return prev
    elif Path(a.matrix).exists():raise FileExistsError(a.matrix)
    labels,cat=book()
    e=Rail(a)
    s,_=e.init([getstate(a.source)])
    doc=dict(device=ident(),params=vars(a),official=False,source_lens=get(s[0]),complete=False,
              prior='Gauss-Newton on sampled residuals minus contact Hessian, with tangent floor')
    print('chords',doc['device'],doc['params'],flush=True)
    A,active,B,H,C,G,ref=e.setup(s,doc,a,labels,cat)
    U,L,doc['profile']=e.project(s,a,cat,A,active,B,H)
    doc['prior_matrix']=host(H)
    Y=e.stencil_lift(a,doc,U,s,ref,G,prev)
    M,test=update(H,L,U,Y-mul(U,C))
    doc.update(update=test,lagrangian=host(M),gradient_evaluations=2*len(U)+1)
    # Optional comparison to dense central differences on the same anchor.
    if a.oracle:
        base=read(a.oracle)
        if not cp.all(s[0]==upload(base['source_lens'])).item():raise ValueError('wrong reference')
        Q=cp.asarray(base['optical_matrix'])
        if not cp.all(cp.isfinite(Q)).item():raise ValueError('invalid reference matrix')
        exact=sym(Q)-C
        def diff(A):
            return dict(joint=maximum(A-exact),chord_error=maximum(mul(U,A-exact)),
                 restricted=maximum(mul(mul(U,A-exact),U.T)))
        doc['external_comparison']=dict(same_lens=True,action_error=maximum(Y-mul(U,Q.T)),
             prior=diff(H),corrected=diff(M))
        print('external comparison',doc['external_comparison'],flush=True)
    doc['complete']=True
    save(a.matrix,doc)
    return doc
def screen(a,raw):
    if raw.get('virtual') and (a.min_changes!=5 or a.max_changes!=5):
        raise ValueError('all five synthetic entries must be replaced')
    if raw.get('row_max_error',1.)>=1.e-9 or not raw.get('complete'):raise RuntimeError('incomplete anchor')
    if Path(a.out).exists() and not a.recover:raise FileExistsError(a.out)
    t=time.monotonic()
    e=Tree(raw,a)
    doc=dict(params=vars(a),device=ident(),official=False,base=raw['params']['source'],
           virtual_base=raw['virtual'],catalogue=e.labels,fields=META+SENS,arms={})
    M,J,doc['check']=e.model(raw,None)
    if Path(a.out).exists():
        prev=read(a.out)
        if not a.recover or prev['base']!=doc['base'] or prev['catalogue']!=e.labels:raise ValueError('old run')
        doc['arms']=prev['arms']
    strategies=dict(chord=M,contact=cp.asarray(raw['prior_matrix']),gn=J)
    for name in a.arms:
        if name in doc['arms']:continue
        state=e.search(strategies[name],name)
        for block in state['offers'].values():
            if not block:continue
            if any(None in m['glass'] for m in block):raise RuntimeError('virtual label at exit')
            Fit.check(None,cp.asarray([m['state'] for m in block]),[m['glass'] for m in block],e.labels,e.table)
        doc['arms'][name]=state
        doc['wall']=time.monotonic()-t
        save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='vH7')
    p.add_argument('--other',default='runs/w6blank2.best.json')
    p.add_argument('--oracle')
    p.add_argument('--out',required=True)
    p.add_argument('--recover',action='store_true')
    p.add_argument('--learn-only',action='store_true')
    p.add_argument('--rank',type=int,default=2,choices=range(1,7))
    p.add_argument('--minimum',type=float,default=2.e-6)
    p.add_argument('--delta',type=float,default=3.e-5)
    p.add_argument('--mech',type=float,default=4.e-6)
    p.add_argument('--step',type=float,default=4.e-6)
    p.add_argument('--order',type=int,nargs=4,default=[7,9,6,8])
    p.add_argument('--prices',type=float,nargs='+',default=[3.e-6,2.e-5,1.5e-4,1.e-3])
    p.add_argument('--cutoff',type=float,default=1.15)
    p.add_argument('--arms',nargs='+',choices=('chord','contact','gn'),default=['chord','contact','gn'])
    p.add_argument('--min-changes',type=int,default=5,choices=range(1,6))
    p.add_argument('--width',type=int,default=64)
    p.add_argument('--sweeps',type=int,default=10)
    p.add_argument('--take',type=int,default=12)
    p.add_argument('--rim',type=int,default=16)
    p.set_defaults(dual=1.e-10,eta=3.e-10,profile='fine',grid=256,portion=1.,damping=0.,
                   fix=3,slots=[7,5,4,6,2],max_changes=5)
    a=p.parse_args()
    a.matrix=str(Path(a.out).with_suffix('.model.json'))
    raw=learn(a)
    if not a.learn_only:
        cp.get_default_memory_pool().free_all_blocks()
        screen(a,raw)

