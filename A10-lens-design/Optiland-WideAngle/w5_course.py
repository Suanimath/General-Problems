"""Power-preserving material homotopy with exact F,d,C catalogue hull for support.
Only labelled endpoints have physical glass. All intermediate and unlocked
states are diagnostics. Use full replay, fixed JSON and judge separately.
"""
from s4_active import chart,merge,coords,alpha,G,names,qp,val,state,SCALES
from s4_lagrange import geometry
from x4corner import SharedRows
from model import excluded,save
from scipy.spatial import ConvexHull,cKDTree
from functools import lru_cache
from pathlib import Path
import json,sys,os,time,numpy as np
import w5_stats
grey=names.index("MISC:Rubin-grey")
known=np.array([i for i,g in enumerate(names) if g not in excluded and np.isfinite(alpha[i]).all()])
ordinary=known[np.max(alpha[known],axis=1)<.022]
# Same denominator n_d-1 in every coordinate, hence a projective image
# of the raw n_F,n_d,n_C hull with positive denominator.
U=coords.copy()
U[:,0]=5./(G[:,1]-1.)
def pack(x):
    y=x.copy();z=x[35:59:3];y[35:59:3]=5.*z/(20.-z)
    return y
def decode(y):
    x=y.copy();z=y[35:59:3];x[35:59:3]=20.*z/(5.+z)
    jac=np.ones(len(x));jac[35:59:3]=100./(5.+z)**2
    return x,jac
def spec(y,I):
    J=y.copy()
    J[35:59]=U[I].ravel();J[59:83]=alpha[I].ravel()
    return J
@lru_cache(None)
def shell(group):
    if not group:return np.empty((0,83)),np.empty(0)
    eq=ConvexHull(U[ordinary]).equations
    eq=eq[np.unique(np.round(eq,9),axis=0,return_index=True)[1]]
    T=np.zeros((len(group),len(eq),83))
    for k,i in enumerate(group):T[k,:,35+3*i:38+3*i]=-eq[:,:3]
    return T.reshape(-1,83),np.tile(-eq[:,3],len(group))
class Cap(Exception):pass

class Model:
    def __init__(self,ref,slots,free,limit,floor=.05,cap=.999954,ds=.5,n=4,m=6,disk=0):
        job,x=chart(ref,float(floor),.13,float(cap));assert not job.pair
        job.__class__=SharedRows;job.split_cap=True;job.dlimit=.019998
        job.extras=tuple(sorted(set(np.arange(ds,30.01,ds))-set(job.fields)))
        self.job=job;self.y0=pack(x);self.I=job.I.copy()
        self.limit=limit;self.calls=self.rejected=0
        self.record=[];self.first=True;self.res=(n,m,disk)
        self.slots=tuple(slots);self.free=tuple(sorted(free))
        assert not (set(self.slots)&set(free)) and 2 not in self.slots and 2 not in self.free
        self.var=np.r_[job.free,np.array([35+3*i+j for i in self.free for j in range(3)],dtype=int)]
        self.sc=SCALES[self.var].copy()
        self.B,self.b=shell(self.free)
        self.goal=self.I.copy();self.goal[list(slots)]=grey
        self.dest=spec(self.y0,self.goal)
        self.path=self.dest-self.y0
        self.path[:35]=0
        for i in range(8):
            if i not in slots:self.path[35+3*i:38+3*i]=self.path[59+3*i:62+3*i]=0
        assert len(self.path)==83
    def evaluate(self,y):
        if self.calls>=self.limit:raise Cap()
        self.calls+=1
        x,jac=decode(y)
        try:
            if self.first:
                r,g,a=state(self.job,x,*self.res)
                self.first=False
            else:r,g,a=self.job.evaluate(x,*self.res[:2])
            if not all(np.isfinite(q).all() for q in (r.v,r.j,g.v,g.j)):raise ArithmeticError('finite')
        except (ValueError,ArithmeticError,AssertionError,OverflowError) as e:
            self.rejected+=1;self.record.append(None);return None
        A=np.vstack([g.j*jac,self.B]);s=np.r_[g.v,self.B@y+self.b]
        cost=val(r);self.record.append([float(cost),float(min(s)),float(min(self.job.T.v))])
        return r.v,r.j*jac,s,A,cost


    def step(self,pt,inc,lm,cap,reserve=0.,center=None,penalty=0.):
        r,J,s,A,cost=pt;v=self.var
        R=J[:,v];a=A[:,v];H=.25*(R.T@R)
        c=.25*((r+J@inc)@R);b=s+A@inc
        if center is not None:
            H.flat[::len(v)+1]+=penalty
            c+=penalty*center[v]
        if reserve:
            b=b.copy();b[28:60]-=reserve;b[-16-len(self.b):-12-len(self.b)]-=reserve
        for j in range(10):
            K=H+np.diag(lm/(self.sc**2))
            d,mu=qp(K,c,b,a)
            size=np.max(abs(d)/self.sc)
            if size<=cap or lm>.2:break
            lm*=max(2.,min(10.,(size/cap)**1.9))
        vec=inc.copy();vec[v]+=d
        return vec,mu,size,lm,float(min(b+a@d)),K
    def adjust(self,y,pt,stop,lm=8e-6,cap=.6,center=None,penalty=0.):
        stop=min(self.limit,stop)
        kept=None
        def merit(pp,Y):
            loss=pp[4]
            if penalty:loss+=.5*penalty*np.sum((Y[self.var]-center[self.var])**2)
            return loss
        def update(Y,p):
            nonlocal kept
            f=merit(p,Y);neg=-np.minimum(p[2],0.)
            rank=f+.02*np.linalg.norm(neg)+min(3.,2*max(neg.max()-1.e-7,0.))
            if kept is None or rank<kept[0]:kept=rank,Y,p
        update(y,pt)

        while self.calls<stop:
            r,J,g,A,cost=pt;vec,mu,length,lm,_,K=self.step(pt,np.zeros(83),lm,cap,0.,y-center if penalty else None,penalty)
            rho=np.clip(2.6*mu+1.e-5,1.e-5,2.)
            if length<1.e-7 and min(g)>-1.e-7:break
            old=merit(pt,y)+np.maximum(-g,0.)@rho
            proxy=r+J@vec
            f0=proxy@proxy/8+np.maximum(-(g+A@vec),0.)@rho
            if penalty:f0+=.5*penalty*np.sum((y[self.var]+vec[self.var]-center[self.var])**2)
            predicted=max(1.e-17,old-f0)
            def value(p,Y):return merit(p,Y)+np.maximum(-p[2],0.)@rho
            accepted=False
            for fraction in (1.,.5,.2):
                if self.calls>=stop:break
                Y=y+vec*fraction;trial=self.evaluate(Y)
                if trial is None:continue
                loss=value(trial,Y);update(Y,trial)
                if min(trial[2])<-1.e-7 and self.calls<stop:
                    delta,_=qp(K,np.zeros(len(self.var)),trial[2],trial[3][:,self.var])
                    if max(abs(delta)/self.sc)<max(.00005,.65*fraction*length):
                        Z=Y.copy();Z[self.var]+=delta
                        alt=self.evaluate(Z)
                        if alt is not None:
                            update(Z,alt)
                            if value(alt,Z)<loss:
                                Y,trial,loss=Z,alt,value(alt,Z)
                if loss<old or (min(trial[2])>-1.e-8 and merit(trial,Y)<merit(pt,y)-1.e-14):
                    gain=(old-loss)/predicted
                    y,pt,accepted=Y,trial,True
                    lm=max(2.e-11,lm*(.37 if gain>.6 else (1. if gain>.1 else 2.)))
                    break
                if fraction==1 and length<.03:break
            if not accepted:
                lm=min(1.,lm*4.5)
                if lm>.3:break
        return kept[1:]


def drive(M,target,rate=.15,toll=5,epsilon=1.e-5):
    x=M.y0.copy();base=M.evaluate(x)
    if base is None:raise ArithmeticError('source')
    states=[(0.,x,base[4],min(base[2]),M.calls)]
    h=rate;t=0.;grid=.0001
    while t<1.-1.e-9 and M.calls<M.limit-1:
        h=min(h,1.-t)
        jump,mu,size,lm,slack,K=M.step(base,h*M.path,epsilon,.58,min(.0025,.036*h*h))
        if size>1.4 and h>grid*4:
            h*=.5;continue
        trial=x+jump
        p=M.evaluate(trial)
        if p is None or (min(p[2])<-.015 and h>.02):
            h*=.5
            if h<grid:break
            continue
        t=min(1.,t+h)
        until=M.limit if t>=1.-1.e-9 else min(M.calls+toll,int(M.limit*.9))
        x,base=M.adjust(trial,p,until,lm=min(.001,max(2.e-6,lm*.5)))
        states.append((t,x,base[4],min(base[2]),M.calls))
        h=min(rate*1.6,h*1.65) if min(base[2])>-.002 else min(rate,h*1.18)
        print(target,'step',round(t,6),'loss',round(base[4],10),'slack',round(min(base[2]),8),'size',round(size,5),'calls',M.calls,flush=True)
    return x,base,states

def pairs(s):return tuple(int(c)-1 for c in s if c.isdigit())

def stat(start,cpu,hist,M):
    return dict(wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu,calls=M.calls,rejects=M.rejected,
         **{k:v-hist[k] for k,v in w5_stats.read().items()})


def course(ref,tag,wanted,unlock='',trials='125',rate='.16',toll='4',eps='.000006',n='4',m='6',disk='0'):
    t=time.monotonic();cpu=time.process_time();hist=w5_stats.read()
    slots=pairs(wanted);free=pairs(unlock)
    out=Path('runs/'+tag+'.json')
    if out.exists():
        q=json.loads(out.read_bytes());assert q['ref']==ref and q['wanted']==wanted and q['unlock']==unlock
        return q
    M=Model(ref,slots,free,int(trials),n=int(n),m=int(m),disk=int(disk))
    x,p,phases=drive(M,tag,float(rate),int(toll),float(eps))
    param=phases[-1][0]
    changes=[]
    for i in free:
        y=x[35+3*i:38+3*i];dist=np.linalg.norm(U[ordinary]-y,axis=1)
        changes.append([i+1,names[M.I[i]],y.tolist(),[names[ordinary[j]] for j in np.argsort(dist)[:4]],min(dist)])
    note=dict(ref=ref,wanted=wanted,unlock=unlock,cap=int(trials),grid=M.res,rate=float(rate),toll=int(toll),
            eps=float(eps),fraction=float(param),loss=float(p[4]),slack=float(min(p[2])),
            ranking_surrogate=True,changes=changes,stats=stat(t,cpu,hist,M),path=[[float(s),float(c),float(g),i]for s,y,c,g,i in phases],
            at_catalogue=bool(not free and param>=1.-1.e-9),trace=M.record)
    np.savez('models/'+tag+'.npz',source=ref,x=x,v=decode(x)[0],path=np.stack([z[1] for z in phases]),I=M.I,goal=M.goal,free=free,slots=slots)
    out.write_text(json.dumps(note,indent=1,allow_nan=False)+'\n')
    print('done',tag,note['loss'],note['slack'],param,note['stats'],changes,flush=True)
    return note

def check():
    M=Model('s4ash',(0,),(1,3,4,5,6),12)
    y=M.y0.copy()
    r,J,g,A,f=M.evaluate(y)
    assert min(g)>-1.e-5 and abs(f-.00293)<.00025, (f,min(g))
    x,j=decode(y)
    assert np.max(abs(x[35:59]-coords[M.I].ravel()))<5.e-13
    v=np.random.default_rng(7251).normal(size=83)
    v[np.setdiff1d(np.arange(83),np.r_[M.var,59:65,68:83])]=0.
    v/=np.linalg.norm(v)
    v+=.08*M.path
    h=7.e-7
    L=M.evaluate(y-h*v);R=M.evaluate(y+h*v)
    ds=abs((R[4]-L[4])/(2*h)-.25*r@(J@v))
    dg=abs((R[2]-L[2])/(2*h)-A@v)
    print('derivatives',ds,dg.max(),dg.argmax(),f,min(g),w5_stats.read(),flush=True)
    assert ds<2.e-6 and dg.max()<2.e-4
if __name__=='__main__':
    print('meter',w5_stats.install(),flush=True)
    for spec0 in sys.argv[1:]:
        if spec0=='check':check()
        else:course(*spec0.split(','))

