"""Full joint Lagrangian Hessian, only in a GPUQ CUDA worker.
The bordered solve uses all geometry variables and 8x6 material directions.
The optical Hessian is differentiated from the discrete pupil adjoint.
"""
import argparse,time
from pathlib import Path
from w6gpu import cp,pulse,get,read,save,ident,getstate,upload,NV,NZ,NY,NC
from w6opt import Solver,NUMD
from w6blank import controls,adapt
from w6pull import Pull,WPN
WM=NZ+24;WMD=WM*(WM+1)//2
NDIM=2*WPN+1
def host(v):return v.get().tolist()
def maximum(v):return host(cp.max(cp.abs(v)))
def asym(v):return maximum(v-v.T)
def sym(v):return .5*(v+v.T)

class Morse(Pull):
    def __init__(self,profile,order,rim,more=()):
        self.mode=profile
        change=(lambda src:adapt(src,controls(profile))) if profile!='original' else None
        Solver.__init__(self,order,rim,extra=('w6pixel.cuh','../o6disp.cuh','w6pull.cuh',
                 'w6glass.cuh','w6morse.cuh',*more),adapt=change)
    def geometry(self,states):
        b=len(states);env=cp.zeros((b,51))
        c=cp.empty((b,NC));q=cp.empty((b,NY))
        self.K('wmPhysical',(b,),128,states,env)
        self.K('geom',(b,),1,states,env,c,q)
        return c,q
    def eig(self,mat):
        n=len(mat)
        assert 1<=n<=64
        E=cp.empty(n);V=cp.empty_like(mat);stats=cp.empty(2)
        res=cp.empty_like(V)
        self.K('wmEigen',(1,),64,mat.copy(),n,E,V,stats)
        self.K('wmRayVerify',(n,),64,mat,E,V,n,res)
        pulse()
        if not cp.all(cp.isfinite(res)).item():raise ArithmeticError('eigensystem')
        return dict(eigenvalues=get(E),jacobi=get(stats),residual=maximum(res),vectors=host(V))
    def conditions(self,s,probes,a,doc,f0):
        h=a.step
        r,c,q,J,G,H,bad=self.stencil(s)
        if bad.item():raise ValueError('stencil')
        short,quality=self.geometry(probes)
        A=cp.empty((NC,WPN))
        self.K('wmContacts',(WPN,),128,short,quality,h,A,bad)
        err=maximum(short[0]-c[0])
        doc['constraints']=get(c[0]);doc['cardinal_error']=err
        # The shortcut is usable only when the smaller envelope yields
        # the same contact values and derivatives as the full search grid.
        info=[err,maximum(A[:,:NZ]-G[0])]
        print('cardinal check',info,flush=True)
        if err>3.e-8 or bad.item():raise ValueError('cardinal check')
        doc['constraint_stencil']=info
        doc['probe_diff']=host(A)
        lm=cp.full(1,a.eta,cp.float64)
        steps=cp.empty((NUMD,NZ+NC+8))
        self.K('wmExact',((NZ*NC+127)//128,),128,f0,A,H,G)
        self.K('solve',(1,NUMD),128,H,G,c,bad,lm,steps)
        mu=cp.empty(NC);gr=cp.empty(WPN);st=cp.empty(6)
        self.K('wmMultipliers',(1,),128,steps,A,f0,mu,gr,st)
        which=cp.empty(NZ,cp.int32);ma=cp.zeros(1,cp.int32);basis=cp.empty((NZ,NZ))
        check=cp.empty(3)
        self.K('wmBasis',(1,),1,A,mu,a.dual,which,ma,basis,check)
        pulse()
        n=int(ma.item())
        if not 0<n<NZ:raise ValueError(('active set',n))
        which=which[:n];B=basis[:NZ-n].copy()
        doc['kkt']=dict(mu=get(mu),minimum_priority=a.dual,active=host(which),slack=host(c[0,which]),
                correction=get(steps[0,:NZ]),step=get(st),null_check=get(check),null=host(B),
                max_geometry_gradient=maximum(gr[:NZ]),gradient=get(gr))
        print('kkt',host(which),get(st),get(check),doc['kkt']['max_geometry_gradient'],flush=True)
        return A,which,B,mu,short[0],gr
    def curvature(self,s,mu,c,step):
        vals=cp.empty(WMD*8)
        bad=cp.zeros(1,cp.int32)
        for off in range(0,WMD*8,256):
            k=min(256,WMD*8-off)
            z=cp.empty((k,NV))
            self.K('wmMixed',((k+63)//64,),64,s,off,k,step,z)
            q,f=self.geometry(z)
            self.K('wmPenalty',(k,),128,q,c,f,mu,vals[off:],bad)
            pulse()
        if bad.item():raise ArithmeticError(('constraints lost rays',bad.get().tolist()))
        curve=cp.zeros((WPN,WPN))
        err=cp.zeros_like(curve)
        self.K('wmCurv',(WMD,),1,step,vals,curve,err)
        pulse(force=True)
        return curve,err
    def projected(self,H,A,active,B,eta):
        n=len(B)
        P=cp.empty((n,n))
        self.K('wmNull',(n,),32,H,B,n,WPN,P)
        diag=self.eig(sym(P))
        ma=len(active)
        buf=cp.empty((NZ+ma,NZ+ma+48));resp=cp.empty((NZ+ma,48));minp=cp.zeros(1)
        bad=cp.zeros(1,cp.int32)
        self.K('wmSchur',(1,),128,H,A,active,ma,eta,buf,resp,minp,bad)
        if bad.item():raise ArithmeticError('singular bordered')
        R=cp.empty((48,48));up=cp.empty((NZ,48));lo=cp.empty((ma,48))
        self.K('wmReduce',(48,),64,H,A,active,ma,eta,resp,R,up,lo)
        pulse(force=True)
        if not cp.all(cp.isfinite(R)).item():raise ArithmeticError('reduction')
        st=dict(pivot=get(minp),stationary=maximum(up),primal=maximum(lo),unsym=asym(R),null_unsym=asym(P))
        red=self.eig(sym(R))
        print('geometry eigenvalues',diag['eigenvalues'],diag['residual'],flush=True)
        print('Schur',st,red['eigenvalues'][:10],flush=True)
        return dict(geometry=diag,material=red,quality=st,eta=eta,raw=host(R),response=host(resp))
    def derivatives(self,s,probe,a,doc):
        j=cp.empty((NDIM,WPN));Y=cp.empty((NDIM,9))
        margin=cp.empty((NDIM,24));bad=cp.zeros(1,cp.int32)
        ref=None
        start=time.monotonic()
        prev=read(a.out) if a.resume else None
        done=0
        if prev:
            previous=dict(prev['params']); previous.pop('resume',None)
            requested=dict(vars(a));requested.pop('resume',None)
            if previous!=requested or prev['source_lens']!=doc['source_lens'] or 'schur' in prev:
                raise ValueError('incompatible or already complete checkpoint')
            done=prev.get('done',0)
            doc['restarted_from']=prev['device']
            doc['previously_complete']=done
            if done:
                j[:done+1]=cp.asarray(prev['jacobians'],cp.float64)
                Y[:done+1]=cp.asarray(prev['values'],cp.float64)
                margin[:done+1].fill(prev['lag_margin'])
        for b in range(NDIM):
            if 0<b<=done:continue
            z=probe[b:b+1]
            obj,r,p,adj=self.image(z,a.grid,bad,True)
            Y[b]=obj
            if ref is None:ref=r.copy()
            self.K('wmDad',(1,),32,r,a.grid,ref,margin[b])
            g,per,raw=self.reverse(z,a.grid,r,p,adj,bad)
            self.K('wmChain',(1,),128,s,z,g,j[b])
            if b==0:
                if bad.item():raise ValueError('base failed')
                if a.verify_row is not None:
                    baseline=upload(getstate(a.source)['direct'][a.verify_row])
                    doc['row_max_error']=maximum(Y[0]-baseline)
                    if not cp.all(cp.abs(Y[0]-baseline)<5.e-10).item():
                        raise ValueError(('base disagreement',doc['row_max_error']))
                doc['central']=dict(score=get(Y[b]),raw_gradient=get(g),gradient=get(j[b]),lag_margin=get(margin[0]))
                if prev:
                    if maximum(upload(prev['central']['score'])-Y[0])>1.e-12:
                        raise ValueError('incompatible score')
                    if maximum(upload(prev['central']['gradient'])-j[0])>1.e-11:
                        raise ValueError('incompatible gradient')
                    for item in ('jacobians','values','lag_margin','done'):
                        if item in prev:doc[item]=prev[item]
                print('central',doc['central']['score'][0],host(cp.min(margin[0])),flush=True)
                A,active,B,mu,slack,gr=self.conditions(s,probe,a,doc,j[b])
                save(a.out,doc)
                if prev and 'contact_terms' in prev and prev['kkt']['mu']==doc['kkt']['mu']:
                    doc['contact_terms']=prev['contact_terms']
                    C=cp.asarray(prev['contact_terms']['matrix'],cp.float64)
                else:
                    C,err=self.curvature(s,mu,slack,a.mech)
                    doc['contact_terms']=dict(matrix=host(C),max_step_difference=maximum(err),norm=maximum(C),step=a.mech)
                print('mechanical Hessian',doc['contact_terms']['norm'],doc['contact_terms']['max_step_difference'],flush=True)
                save(a.out,doc)
                if a.contacts_only:return
            if b and (b%16==0 or b==NDIM-1):
                if bad.item():raise ValueError(('invalid stencil',b))
                print('derivative',b,host(cp.min(margin[:b+1])),time.monotonic()-start,flush=True)
                doc.update(done=b,values=host(Y[:b+1]),jacobians=host(j[:b+1]),lag_margin=host(cp.min(margin[:b+1])))
                save(a.out,doc)
        if doc['lag_margin']<0.:raise ValueError('lag interpolation breakpoint')
        H=cp.empty((WPN,WPN));diff=cp.empty((WPN,2))
        self.K('wmHessian',(WPN,),128,j,Y,a.step,H,diff)
        pulse()
        M=sym(H)-C
        doc.update(optical_matrix=host(H),max_hessian=maximum(H),raw_asym=asym(H),
                   score_diff=host(diff),gradient_error=maximum(diff[:,1]),
                   lagrangian=host(M))
        print('joint Hessian',doc['max_hessian'],doc['raw_asym'],doc['gradient_error'],flush=True)
        save(a.out,doc)
        doc['schur']=self.projected(M,A,active,B,a.ridge)
        doc['time_with_thermal_holds']=time.monotonic()-start
        save(a.out,doc)
def main(a):
    if Path(a.out).exists() and not a.resume:raise FileExistsError(a.out)
    if a.resume and not Path(a.out).exists():raise FileNotFoundError(a.out)
    e=Morse(a.profile,tuple(a.order),a.rim)
    src=getstate(a.source)
    s,_=e.init([src])
    u=cp.empty((NDIM,NV))
    e.K('wmProbes',(NDIM,),1,s,a.step,u)
    doc=dict(device=ident(),params=vars(a),official=False,glass=src['glass'],source_lens=get(s[0]),
        columns='29 geometry+8 x (5/(nd-1),50(nF-nC)/(nd-1),1350(.3nF-nd+.7nC)/(nd-1),alpha F d C)',
        cost='half pupil rays per merit and again per adjoint. 12 fields and wavelengths including symmetric x. active curvature per probe 60 cardinal plus 33 d chiefs',
        angles='0 10 20 30',multiplier_fit='magnitude active primal complementarity stationary eta')
    print('morse',doc['device'],doc['params'],flush=True)
    e.derivatives(s,u,a,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='runs/w6blank2.best.json')
    p.add_argument('--profile',default='fine')
    p.add_argument('--grid',choices=(128,256,512),default=256,type=int)
    p.add_argument('--step',type=float,default=2.e-5)
    p.add_argument('--verify-row',type=int)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--mech',type=float,default=1.2e-5)
    p.add_argument('--dual',type=float,default=1.e-10)
    p.add_argument('--eta',type=float,default=3.e-10)
    p.add_argument('--ridge',type=float,default=0.)
    p.add_argument('--contacts-only',action='store_true')
    p.add_argument('--order',type=int,nargs=4,default=[10,12,8,10])
    p.add_argument('--rim',type=int,default=64)
    p.add_argument('--out',required=True)
    main(p.parse_args())

