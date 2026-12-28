"""Local material projection with a physical Snell safety inequality."""
from x4safe import *
from x4T import x4price
from types import FunctionType

def menu(src,dst,floor,cosine,extra=''):
    assert dst.startswith('x4')
    def initialized(*args,**kw):
        kw['gridstep']=.125
        job,x=setup(*args,**kw)
        assert job.slot==13 and job.I[2]==grey
        job.__class__=Safe;job.cosine=float(cosine);job.floor=float(floor);job.cap_limit=.9965
        for j in range(8):
            if str(j+1)in extra:job.lock[j]=True
        r,g,_=state(job,x,6,7,256)
        direct=geometry(job,x)
        rr,gg,_=state(job,direct,6,7,256)
        assert np.max(abs(g.v-gg.v))<1.e-9 and abs(val(rr)-val(r))<1.e-10
        y=np.r_[x,alpha[job.I].ravel()]
        r,g,_=state(job,y,6,7,256)
        q=np.random.default_rng(955).normal(size=len(y));q/=np.linalg.norm(q)
        h=5.e-7
        lo=job.evaluate(y-h*q,6,7)[1]
        hi=job.evaluate(y+h*q,6,7)[1]
        err=np.max(abs((hi.v[-3:]-lo.v[-3:])/(2*h)-g.j[-3:]@q))
        assert err<3.e-7
        state(job,direct,6,7,256)
        print(src,job.cosine,'derivative_error',err,'proof',proof(job,direct),'loss',val(r),'slack',min(g.v),flush=True)
        return job,x
    f=x4price.sweep
    gen=FunctionType(f.__code__,dict(f.__globals__,setup=initialized),f.__name__,f.__defaults__)
    gen(src,dst,'real',floor)

if __name__=='__main__':
    for spec in sys.argv[1:]:menu(*spec.split(','))

