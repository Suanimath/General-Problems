"""Inspect line-search feasibility for spherical stop motion."""
from x4mount import *
def run(src):
    z,I=load(src)
    job,_=bright(src,fix=[True]*8,gridstep=.125,floor=.001)
    job.zero=int(np.argmax(abs(z[:16])))
    x=np.r_[z,E0,F0];r,g,M=state(job,x,5,6,0)
    keys=labels(job)+[f'T{i}'for i in range(12)]
    ix=np.flatnonzero(g.v<.004)
    print(src,'base',val(r),[(keys[i],round(a,9))for i,a in enumerate(g.v)if a<.004],flush=True)
    cols=np.delete(np.arange(33),[job.zero,31]);w=SCALES[cols]
    J=r.j[:,cols];A=g.j[:,cols]
    h=.25*r.v@J;H=.25*J.T@J
    for lm in (2.e-6,2.e-5,2.e-4,.002,.02,.25,2.,100.):
        Q=H+np.diag(lm/w**2)
        d,du=qp(Q,h,g.v,A)
        step=np.zeros(35);step[cols]=d
        print('lm',lm,'slope',h@d,'norm',max(abs(d/w)),'axis',cols[np.argmax(abs(d/w))],flush=True)
        for frac in (1.,.125,.01,.0001):
            y=x+frac*step
            try:
                q,b,_=job.evaluate(y,5,6)
                print(' eval',frac,'diff',round((val(q)-val(r))*1.e6,6),
                    'pred',round((h@d*frac+.5*frac**2*d@H@d)*1.e6,6),
                    'gmin',keys[b.v.argmin()],round(min(b.v),8),flush=True)
            except (ValueError,ArithmeticError)as exc:print(' fail',frac,str(exc)[:80],flush=True)
if __name__=='__main__':run(sys.argv[1])

