"""Analytic transmitted-cosine barrier for the physical third rear stop.

Target pupil coordinates u=(0,+1) at 30 degrees are meridional. At this
positive radial rim the two third-lens heights have the same y sign. This
fact is verified against a reverse Snell trace for every studied chart.
The hard lower bound avoids relying on a singular grazing refraction.
"""
from x4mount import *
from x4faceaudit import reverse
from optimize import cat
import optimize

class Safe(Task):
    floor=.6
    cosine=.15
    def evaluate(self,x,n,m):
        assert self.slot==13 and len(x)in(35,59,83) and self.fields[-1]==30.
        original=optimize.otf
        def sensor(*args,**kw):
            a=args[0];pr=args[4]
            w=kw.get('energy_weights')
            if w is None:w=grid(1)[1:-3,2]
            self.T=((2.*pr[:,:,5:,5]).exp()*w).sum(2).ravel()
            y0=pr[-1,:,1,10].sqrt()
            y1=pr[-1,:,1,11].sqrt()
            def sag(c,y):return c*y*y/(1.+(1.-(c*y)*(c*y)).sqrt())
            dz=a[20]+sag(a[5],y1)-sag(a[4],y0)
            dy=y1-y0
            k=a[5]*y1
            numer=dy*(1.-k*k).sqrt()+dz*k
            n3=G[self.I[2]] if len(x)==35 else a[46:49]
            self.ct2=1.-numer*numer*n3*n3/(dy*dy+dz*dz)
            assert self.ct2.v.min()>0.
            return original(*args,**kw)
        optimize.otf=sensor
        try:r,g,M=super().evaluate(x,n,m)
        finally:optimize.otf=original
        return r,cat([g,self.T-self.floor,self.ct2-self.cosine**2]),M

def setup13(src,cosine,floor,guard=1.,step=.125):
    z,I=load(src)
    job,_=bright(src,fix=[True]*8,gridstep=step,floor=floor,guard=guard)
    job.__class__=Safe;job.cosine=cosine;job.slot=13
    job.zero=int(np.argmax(abs(z[:16])))
    job.cap_limit=.9965
    y=np.r_[z,E0,F0];y[31]=0.
    return job,y

def proof(job,y):
    s,j,R=optical(y[:33],job.I,job.slot,*y[33:35])
    ct=np.array([reverse(s,j,R,30.,w,np.array([[0.,1.]]))['cos_transmitted'][5]for w in range(3)])
    assert max(abs(np.sqrt(job.ct2.v)-ct))<1.e-7
    return ct.tolist()

def test(src):
    job,y=setup13(src,.1,.4)
    r,g,M=state(job,y,4,5,0)
    a=proof(job,y)
    rng=np.random.default_rng(98887)
    v=rng.normal(size=len(y));v[31:]=0.;v/=np.linalg.norm(v)
    h=2.e-7
    l=job.evaluate(y-v*h,4,5)[1]
    u=job.evaluate(y+v*h,4,5)[1]
    err=np.max(abs((u.v[-3:]-l.v[-3:])/(2.*h)-g.j[-3:]@v))
    print(src,a,err,flush=True)
    assert err<1.e-6

def optimize_safe(src,dst,cosine,floor,mode='quick',guard='1'):
    assert dst.startswith('x4') and not Path('models/'+dst+'.json').exists()
    tick=time.monotonic();cosine=float(cosine);floor=float(floor);guard=float(guard)
    job,y=setup13(src,cosine,floor,guard)
    plans=dict(quick=[(4,5,46,0),(5,6,35,0)],short=[(4,5,40,0)],
       full=[(4,5,49,0),(5,6,48,0),(6,7,35,256),(8,10,28,256)],
       local=[(5,6,24,0),(6,8,26,256),(8,10,32,256)],
       tense=[(6,7,28,256),(8,10,28,256)])
    traj=[];schedule=plans[mode]
    for n,m,cycles,disk in schedule:
        with contextlib.redirect_stdout(io.StringIO()):
            y=solve(job,y,n,m,cycles,disk,True,lm=1.e-6,marker=traj)
        print(src,dst,cosine,n,'raw',round(traj[-1]['raw'],10),'slack',round(traj[-1]['slack'],8),
              'cos',np.sqrt(job.ct2.v[0]),'T',job.T.v.min(),'accept',traj[-1]['accepted'],flush=True)
    r,g,M=state(job,y,n,m,disk)
    ct=proof(job,y)
    a=optical(y[:33],job.I,13,*y[33:35])
    d=mtf(a,256)
    free=np.delete(np.arange(33),[31,job.zero])
    ix=np.flatnonzero(g.v<1.e-6)
    C=g.j[ix][:,free];norm=np.linalg.norm(C,axis=1)
    grad=.25*r.v@r.j[:,free]
    mu,err=nnls((C/norm[:,None]).T,grad,maxiter=230);mu/=norm
    keys=labels(job)+[f'T_{f}_{w}'for f in job.fields for w in 'FdC']+['ct2_'+w for w in 'FdC']
    assert len(keys)==len(g.v)
    doc=dict(src=src,estimate=d['score'][0],T_min=float(np.min(d['absorption_only_transmission'])),slack=float(g.v.min()),steps=schedule,
        safety=guard,solver=traj,mtf=d,value=val(r),residual=err,raw_norm=float(np.linalg.norm(grad)),cosines=ct,
        min_cosine=cosine,exposure_threshold=floor,elapsed=time.monotonic()-tick,multipliers={keys[k]:v for k,v in zip(ix,mu)})
    save(dst,y[:33],job.I,13,*y[33:35],predicted=val(r),gap=.0003*guard,margin=doc['slack'])
    Path('runs/'+dst+'_wave.json').write_text(json.dumps(doc,indent=1)+'\n')
    print('safe',dst,doc['estimate'],doc['T_min'],ct[0],doc['slack'],round(doc['elapsed'],2),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='test':
        for src in sys.argv[2:]:test(src)
    else:
        for spec in sys.argv[1:]:optimize_safe(*spec.split(','))

