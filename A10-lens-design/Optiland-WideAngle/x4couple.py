"""Spectral optimization, rounded in the KKT tangent of a cemented group."""
from x4contact import *
from x4carry import track
from x4T import x4price
from x4path import W
from types import FunctionType

def initialize(*args,**kw):
    kw['gridstep']=.125
    job,x=setup(*args,**kw)
    assert job.slot==13 and job.I[2]==grey and job.lock[2]
    job.__class__=Contact
    job.cap_limit=.9965;job.floor=.642
    return job,merge(x)

def test_spectrum(job,x):
    v=np.r_[x,alpha[job.I].ravel()]
    z=geometry(job,x);r0,g0,_=state(job,z,5,6,256)
    r,g,_=state(job,v,5,6,256)
    assert abs(val(r)-val(r0))<1.e-11 and np.max(abs(g0.v-g.v))<1.e-8
    eps=5.e-7
    q=np.random.default_rng(21541).normal(size=83);q[41:44]=0.;q[65:68]=0.;q[33:35]=0.
    q/=np.linalg.norm(q)
    lo,b,_=job.evaluate(v-eps*q,5,6)
    hi,d,_=job.evaluate(v+eps*q,5,6)
    lag=float(np.max(abs((d.v-b.v)/(2*eps)-g.j@q)))
    err=abs((val(hi)-val(lo))/(2*eps)-.25*r.v@(r.j@q))
    print('sensitivity',lag,err,'score',val(r),'slack',min(g.v),flush=True)
    assert lag<1.e-5 and err<1.e-6

def fit(src,dst,lock='37',floor='.642',mode='std'):
    assert dst.startswith(('x4','s4')) and not Path('models/'+dst+'.npz').exists()
    job,x=initialize(src)
    job.lock[:]=[str(i+1)in lock for i in range(8)]
    assert job.lock[job.I==grey].all()
    job.floor=float(floor)
    test_spectrum(job,x)
    start=time.monotonic();trace=[]
    plan=dict(quick=[(4,5,31,0),(5,6,22,0)],
         std=[(4,5,42,0),(5,6,39,0),(6,7,31,256)],
         local=[(5,6,29,0),(6,7,28,256)])
    for n,m,cycles,disk in plan[mode]:
        with contextlib.redirect_stdout(io.StringIO()):
            x=merge(solve(job,x,n,m,cycles,disk,True,lm=2.e-6,marker=trace))
        print(src,dst,n,trace[-1]['raw'],trace[-1]['slack'],trace[-1]['accepted'],flush=True)
    r,g,M=state(job,x,7,8,256)
    spectra=x[35:59].reshape(8,3)
    ids=known[(known!=grey)&(alpha[known].max(1)<.022)]
    err,k=cKDTree(coords[ids]).query(spectra)
    nearest=ids[k];nearest[job.lock]=job.I[job.lock];err[job.lock]=0.
    doc=dict(key=src,actual=False,joint=True,stages=trace,seconds=time.monotonic()-start,score=val(r),slack=min(g.v),
             locked=lock,floor=job.floor,T_min=min(job.T.v),nearest=[names[k]for k in nearest],distance=err.tolist())
    Path('runs/'+dst+'.json').write_text(json.dumps(doc,indent=1)+'\n')
    np.savez('models/'+dst+'.npz',I=job.I,closest=nearest,x=x,lock=job.lock,slot=job.slot)
    print('fit',src,dst,val(r),doc['T_min'],min(g.v),doc['nearest'],flush=True)

def project(src,dst,kind='soft',floor='.64'):
    assert dst.startswith(('x4','s4')) and not Path('models/'+dst+'.npz').exists()
    def init(*args,**kw):
        job,x=initialize(*args,**kw);job.floor=float(floor)
        if kind!='soft':test_spectrum(job,x)
        return job,x
    def predicted(job,x,t,mult):
        Q,D,S,Q0=x4price.profile(t,mult)
        T=job.T
        b=(T.j/T.v[:,None])[:,t[4]]
        C=np.column_stack((np.log(T.v),b[:,32:]))+b[:,:32]@D
        if not hasattr(job,'exposure_check'):
            v=np.r_[x,alpha[job.I].ravel()]
            q=np.random.default_rng(80804).normal(size=len(v))
            q[41:44]=0.;q[65:68]=0.;q[33:35]=0.;q/=np.linalg.norm(q)
            h=1.e-6
            job.evaluate(v-h*q,6,7);lo=np.log(job.T.v)
            job.evaluate(v+h*q,6,7);hi=np.log(job.T.v)
            job.T=T
            job.exposure_check=float(np.max(abs((hi-lo)/(2*h)-(T.j@q)/T.v)))
            assert job.exposure_check<1.e-6
        return Q,D,S,Q0,C,job.exposure_check
    def fresh(f,**updates):
        return FunctionType(f.__code__,dict(f.__globals__,**updates),f.__name__,f.__defaults__)
    scenarios=fresh(x4price.scenarios,predicted=predicted)
    sweep=fresh(x4price.sweep,setup=init,scenarios=scenarios)
    sweep(src,dst,kind,floor)

def tow(menu,prefix,rows,floor='.635'):
    p=np.load('models/'+menu+'.npz')
    ref=str(p['ref'])
    for k in map(int,rows.split('+')):
        dst=prefix+str(k)
        assert dst.startswith(('x4','s4')) and not Path('runs/'+dst+'_lift.json').exists()
        job,_=initialize(ref);job.floor=float(floor)
        x=np.r_[p['base'],alpha[job.I].ravel()]
        idx=p['I'][k]
        target=np.r_[x[:35],coords[idx].ravel(),alpha[idx].ravel()]
        start=time.monotonic()
        y,trace=track(job,x,target,n=4,m=5,start=.24,maxiter=82)
        if trace['fraction']>.999999:
            z=merge(np.r_[transfer(y[:33],W,G[idx]),y[33:35]])
            d=mtf(joint(z,idx),128)
            trace.update(estimate=d['score'][0],T_min=float(np.min(d['absorption_only_transmission'])))
            save(dst,z[:33],idx,13,*z[33:35],joint=True,contact_after_element=3,predicted=trace['loss'],gap=job.gap,margin=trace['slack'])
        trace.update(menu=menu,row=k,seconds=time.monotonic()-start,ids=[names[q]for q in idx])
        Path('runs/'+dst+'_lift.json').write_text(json.dumps(trace,indent=1)+'\n')
        print('joint',dst,trace['fraction'],trace.get('estimate'),trace.get('T_min'),trace['evaluations'],round(trace['seconds'],1),flush=True)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])

