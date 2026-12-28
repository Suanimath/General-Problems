"""A transmission-constrained single-grey branch of the relaxed KKT solver.
T is bulk *power* transmission integrated over each unclipped pupil.
All 4x3 exposure inequalities use a common lower limit. They are engineering
constraints on the search, not modifications to the public challenge.
"""
from s4_lagrange import *
from optimize import cat,D
import optimize
import x4price
from types import FunctionType

class Bright(Task):
    floor=.65
    def evaluate(self,x,n,m):
        # Tap the nominal beam from this private surrogate, preserving the
        # original OTF, pupil normalization, OPD and frequency computation.
        otf=optimize.otf
        def measure(*args,**kwargs):
            beam=args[4]
            weights=kwargs.get('energy_weights')
            if weights is None:weights=grid(1)[1:-3,2]
            self.T=((2.*beam[:,:,5:,5]).exp()*weights).sum(2).ravel()
            return otf(*args,**kwargs)
        optimize.otf=measure
        try:r,g,M=super().evaluate(x,n,m)
        finally:optimize.otf=otf
        active=cat([g,self.T-self.floor])
        return r,active,M

def bright(*args,floor=.65,**kwargs):
    job,x=setup(*args,**kwargs)
    job.__class__=Bright;job.floor=floor
    return job,x

def fit(src,tag,lock='2357',floor='0.65',mode='std'):
    assert tag.startswith('x4')
    tick=time.monotonic()
    job,x=bright(src,gridstep=.25,floor=float(floor))
    job.lock[:]=[str(i+1)in lock for i in range(8)]
    assert (job.I==grey).sum()==1 and job.lock[job.I==grey].all()
    r,g,M=state(job,x,6,7,256)
    a,b=x4price.logthrough(job,np.r_[x,alpha[job.I].ravel()])
    assert np.max(abs(np.exp(a)-job.T.v))<1.e-9
    assert np.max(abs(b[:,:59]*np.exp(a[:,None])-job.T.j))<1.e-8
    start=dict(value=val(r),transmission_min=float(job.T.v.min()),slack=min(g.v))
    print(src,'start',start,flush=True)
    settings={'std':[(5,6,53,0),(6,7,35,256)],'fast':[(4,5,34,0),(5,6,27,256)],'slow':[(5,6,74,0),(7,8,55,0),(7,8,35,256)]}
    stages=[];X=[x]
    for n,m,limit,disk in settings[mode]:
        x=solve(job,x,n,m,limit,disk,True,verbose=20,marker=stages)
        X.append(x)
    r,g,M=state(job,x,8,10,256)
    k=np.flatnonzero(g.v<1.e-6)
    col=np.delete(np.arange(33),job.zero)
    V=g.j[k][:,col];s=np.linalg.norm(V,axis=1)
    lam,norm=nnls((V/s[:,None]).T,.25*r.v@r.j[:,col]);lam/=s
    exposure=np.zeros(12)
    for j,i in enumerate(k):
        if i>=len(g.v)-12:exposure[i-len(g.v)+12]=lam[j]
    spectra=x[35:59].reshape(8,3)
    ids=known[(known!=grey)&(alpha[known].max(1)<.023)]
    e,p=cKDTree(coords[ids]).query(spectra)
    nearest=ids[p];nearest[job.lock]=job.I[job.lock];e[job.lock]=0.
    rec=dict(key=src,actual=False,stages=stages,initial=start,seconds=time.monotonic()-tick,score=val(r),slack=min(g.v),
             locked=lock,floor=job.floor,throughput=job.T.v.tolist(),prices=exposure.tolist(),stationarity=norm,
             nearest=[names[k]for k in nearest],distance=e.tolist(),spectra=spectra.tolist())
    print(tag,val(r),'min T',job.T.v.min(),'prices',max(exposure),'nearest',rec['nearest'],'delta',e,flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(rec,indent=1)+'\n')
    np.savez('models/'+tag+'.npz',I=job.I,closest=nearest,x=x,X=np.stack(X),lock=job.lock,slot=job.slot)

def scan(src,tag,threshold='0.65'):
    floor=json.loads(Path('runs/'+src+'.json').read_text())['floor']
    def init(*args,**kwargs):return bright(*args,**kwargs,floor=floor)
    f=x4price.sweep
    sweep=FunctionType(f.__code__,dict(f.__globals__,setup=init),f.__name__,f.__defaults__)
    sweep(src,tag,'soft',threshold)

if __name__=='__main__':
    {'fit':fit,'scan':scan}[sys.argv[1]](*sys.argv[2:])

