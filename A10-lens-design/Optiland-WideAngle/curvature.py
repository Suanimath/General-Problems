"""Second variation of the Lagrangian for joint geometric and glass changes.

The input order is 33 normalized geometric variables, EFL and f/#, three
dispersion coordinates per element, and three bulk optical depths per mm
per element.  Eliminate one curvature gauge and hold EFL and f/# fixed.
"""
from optimize import *
from polish import loss
from shadow import labels
from scipy.optimize import nnls

known=json.loads(Path('runs/bulk_power.json').read_text())['known']
alpha=np.array([known.get(key,[np.nan]*3)for key in names])
features=np.column_stack([coords,alpha])
universe=np.flatnonzero(np.isfinite(features).all(axis=1))


class Split(Task):
    def evaluate(self,x,n,m):
        r,g,M=super().evaluate(x,n,m)
        if hasattr(self,'apex'):
            assert labels(self)[-3]=='stop_axis_out'
            g.v[-3]+=self.stop_clearance-self.apex
        return r,g,M


def setup(key):
    cfg=json.loads(Path('runs/'+key+'_envelope.json').read_text())
    gap,margin,cl,dl,E,F=cfg['reserve']
    job,nom=prepare(key,gap,margin)
    job.__class__=Split
    job.full_stop=cfg.get('flat_support',False)
    if 'apex' in cfg:job.apex=cfg['apex']
    job.stop_clearance=cl;job.dlimit=dl;job.cap_limit=cfg.get('cap_limit',.995)
    job.blank_buffer=cfg.get('blank_buffer',(1.00135,.00015))
    assert job.slot in (3,4) and len(job.extras)>=230 and not job.full_stop
    assert np.max(abs(nom[-2:]-[E,F]))<1e-8
    z=transfer(nom[:33],G[job.I],np.full((8,3),1.65))
    x=np.r_[z,E,F,coords[job.I].ravel(),alpha[job.I].ravel()]
    return job,nom,x


def expansion(key,n=6,m=7):
    job,nom,x=setup(key)
    def ev(y):
        return job.evaluate(y,n,m)
    base=ev(nom)
    old=ev(x[:59])
    r,g,M=ev(x)
    for t,u,v in zip(base,old,(r,g,M)):
        assert np.max(abs(t.v-v.v))<1e-7 and np.max(abs(u.v-v.v))<1e-10
        assert np.max(abs(u.j-v.j[...,:59]))<1e-9
    zero=int(np.argmax(abs(x[:16])))
    free=np.delete(np.arange(33),zero)
    cols=np.r_[free,np.arange(35,83)]
    sel=np.flatnonzero(g.v<4e-7)
    mn=[labels(job)[k]for k in sel]
    J=r.j[:,cols]
    grad=(r.v@J)*.25
    jac=g.j[sel][:,cols]
    lm,res=nnls(jac[:,:32].T,grad[:32])
    normgrad=float(np.linalg.norm(grad[:32]))
    print('curvature',key,'loss',loss(r),'active',mn,'residual',res,'gradient',normgrad,flush=True)
    assert np.linalg.matrix_rank(jac[:,:32])==len(sel)
    def derivative(y):
        rr,gg,_=ev(y)
        return ((rr.v@rr.j)*.25-lm@gg.j[sel])[cols]
    rng=np.random.default_rng(5310726)
    tests=[]
    for k in (slice(35,59),slice(59,83),slice(35,83)):
        vec=np.zeros(83);vec[k]=rng.normal(size=len(x[k]));vec/=np.linalg.norm(vec)
        step=8e-6
        data1=ev(x+vec*step);data2=ev(x-vec*step)
        err=[]
        for a,b,c in zip((r,g,M),data1,data2):
            pred=a.j@vec;obs=(b.v-c.v)/(2.*step)
            err.append(float(np.linalg.norm(obs-pred)/max(1.e-8,np.linalg.norm(pred))))
        print('tangent',k,err,flush=True)
        assert max(err)<.001
        tests.append(err)
    h=np.r_[np.full(16,5.e-6),np.full(15,1.2e-5),7.e-6,1.5e-5,0.,0.,
            np.tile([4.e-6,5.e-6,1.5e-5],8),np.full(24,1.8e-5)]
    def diff(col):
        d=np.zeros(83);d[col]=h[col]
        return (derivative(x+d)-derivative(x-d))/(2*h[col])
    t=time.monotonic()
    raw_hess=np.stack([diff(k)for k in cols],axis=1)
    sym=float(np.linalg.norm(raw_hess-raw_hess.T)/np.linalg.norm(raw_hess))
    H=(raw_hess+raw_hess.T)*.5
    gauss=J.T@J*.25
    error=[]
    for k in range(4):
        q=rng.normal(size=len(cols))
        q[32:56]*=.3;q[56:]*=.1;q/=np.linalg.norm(q)
        v=np.zeros_like(x);v[cols]=q
        step=5e-6
        obs=(derivative(x+v*step)-derivative(x-v*step))/(2*step)
        error.append(float(np.linalg.norm(obs-H@q)/np.linalg.norm(obs)))
    print('symmetry',sym,'HVP error',max(error),'seconds',round(time.monotonic()-t,2),flush=True)
    assert sym<.001 and max(error)<.001
    return dict(x=x,I=job.I,slot=job.slot,loss=loss(r),H=H,gauss=gauss,cols=cols,jac=jac,grad=grad,
          lm=lm,nnls=res,sym=sym,hvp=error,tests=tests,active=mn,n=n,m=m,zero=zero)


def reduce(d,blend,regularization):
    # Substitution R=[T;I] restricted to the active tangent. The exact curvature
    # term contains both the residual's Hessian and the multiplier terms.
    H=d['H']*blend+d['gauss']*(1.-blend)
    K=H.copy()
    R0=np.r_[np.full(16,1.),np.full(15,.28),1.,2.5][d['cols'][:32]]
    K[np.arange(32),np.arange(32)]+=regularization*R0**2
    jac=d['jac'];C=jac[:,:32];D=jac[:,32:]
    C0=np.linalg.norm(C,axis=1)
    C=C/C0[:,None];D=D/C0[:,None]
    T0=np.linalg.lstsq(C,-D,rcond=None)[0]
    N=np.linalg.qr(C.T,mode='complete')[0][:,len(C):]
    Q=N.T@K[:32,:32]@N
    ev,V=np.linalg.eigh(Q)
    # Trust damping in the nullspace. This guard is recorded and never
    # interpreted as a proof of the sign of the undamped Hessian.
    floor=max(regularization*.02,2.e-7 if ev.min()<=0 else 1.e-11)
    eig=np.maximum(ev,floor)
    T=T0-N@(V/eig)@V.T@N.T@(K[:32,:32]@T0+K[:32,32:])
    if np.max(abs(C@T+D))>5.e-9:
        T+=np.linalg.lstsq(C,-D-C@T,rcond=None)[0]
    assert abs(C@T+D).max()<1.e-7
    R=np.vstack([T,np.eye(48)])
    eff=R.T@K@R
    step=np.zeros((33,48));step[d['cols'][:32]]=T
    return step,R.T@d['grad'],(eff+eff.T)*.5,ev


def profile(key):
    d=expansion(key,int(os.getenv('JET_N',6)),int(os.getenv('JET_M',7)))
    configs=[[0.,2.e-7],[.65,2.e-7],[1.,2.e-7],[1.,2.e-6],[1.,1.e-8]]
    d.update(settings=configs)
    for i,(b,l) in enumerate(configs):
        t,u,r,e=reduce(d,b,l)
        d['T'+str(i)]=t;d['u'+str(i)]=u;d['R'+str(i)]=r;d['eig'+str(i)]=e
        print('profile',key,i,'min eig(G)',e.min(),'min eig(material)',np.linalg.eigvalsh(r).min(),flush=True)
    np.savez('models/'+key+'_curvature.npz',**d)
    brief={k:np.asarray(v).tolist()for k,v in d.items() if k in
       ('loss','sym','hvp','tests','active','settings','zero','nnls','lm') or k.startswith('eig')}
    Path('runs/'+key+'_curvature.json').write_text(json.dumps(brief,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    for key in sys.argv[1:]:profile(key)
