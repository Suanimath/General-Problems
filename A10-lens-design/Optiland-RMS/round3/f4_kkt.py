"""Primal-dual Newton corrections on a selected physical stop and contact pattern."""
from pathlib import Path
from hashlib import sha256
import ctypes as ct, json, subprocess,sys, time
from functools import lru_cache
import numpy as np
from scipy.linalg import null_space
T=np.longdouble
assert np.finfo(T).nmant>=63
N=25
# Variables are 100 times all but the fixed first curvature, eleven unscaled
# distances, defocus in units of 0.05 mm, target focal length, and F number.
S=np.array([1.]*11+[2.5]*11+[.5,.6,.12],dtype=T)
ALL=[name for i in range(12)for name in (f'center[{i}]',f'edge[{i}]')]+['track','efl','f_number']
PRIMARY=[1,10,19,20,22,24,25,26]
def path(key):return Path('models/'+key+'.json')
def read(key):return json.loads(path(key).read_text())
def write(name,d):Path('runs/'+name+'.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def digest(f):return sha256(Path(f).read_bytes()).hexdigest()
def build():
    for fast in (True,False):
        so='runs/f4_kkt'+('_fast'if fast else '')+'.so'
        args=['g++','-march=native','-std=c++17','-fPIC','-shared','-O3','-fno-math-errno']
        if fast:args.append('-DFAST')
        subprocess.run([*args,'f4_kkt.cpp','-o',so],check=True)
        print('built',so)
@lru_cache(None)
def library(fast):
    f=ct.CDLL('runs/f4_kkt'+('_fast'if fast else '')+'.so')
    f.run.argtypes=[ct.c_void_p]*3+[ct.c_int]*2+[ct.c_double if fast else ct.c_longdouble]*2+[ct.c_void_p]
    return f
@lru_cache(None)
def grid(n,m,fast):
    assert m%2==0
    r,w=np.polynomial.legendre.leggauss(n)
    phi=np.arange(m//2+1,dtype=T)*np.arccos(T(-1))/(m//2)
    weights=np.ones(len(phi),dtype=T)*2/m
    weights[0]/=2;weights[-1]/=2
    return np.array([(np.sqrt((1+T(x))/2)*np.sin(t),np.sqrt((1+T(x))/2)*np.cos(t),T(v)*wt/2)
                     for x,v in zip(r,w)for t,wt in zip(phi,weights)],dtype=float if fast else T)
def pack(cfg):
    return np.array([*cfg['z'][:23],cfg['z'][24],cfg['efl'],cfg['fno']],dtype=T)
class Local:
    def __init__(self,cfg,active=PRIMARY):
        self.cfg=cfg
        self.face=cfg['slot']-6
        assert self.face>=0 and not cfg['cement']
        glasses=json.loads(Path('glass.json').read_text())
        self.glass=np.array([glasses[s]for s in cfg['ids']],dtype=T)
        self.ix=np.array(active)+1
        self.names=[ALL[i]for i in active]
        self.origin=pack(cfg)
        self.steps=[0,0]
    def eval(self,x,quad=(16,64),fast=False):
        self.steps[int(fast)]+=1
        dt=float if fast else T
        u=np.ascontiguousarray(x,dtype=dt)
        g=np.ascontiguousarray(self.glass,dtype=dt)
        q=grid(*quad,fast)
        out=np.empty((40,N+1),dtype=dt)
        assert u.shape==(26,) and g.shape==(6,3)
        ret=library(fast).run(u.ctypes.data,g.ctypes.data,q.ctypes.data,len(q),self.face,
                       self.cfg['rim_scale'],self.cfg['rim_extra'],out.ctypes.data)
        assert ret==len(out) and np.isfinite(out).all(),ret
        z=out.astype(T)
        z[:,1:]*=S
        return z
    def target(self):
        v=[]
        for name in self.names:
            if name=='f_number':a=T('4.08')-T(self.cfg['fno'])
            elif name=='efl':a=T(self.cfg['reserve'])
            elif name=='track':a=T(2)*T(self.cfg['reserve'])
            elif name.startswith(('center','edge')) and int(name.split('[')[1][:-1])%2 and name!='center[11]':
                a=T(self.cfg['gap'])
            else:a=T(self.cfg['reserve'])
            v.append(a)
        return np.array(v,dtype=T)
    def sample(self,x,quad=(16,64),fast=False):
        z=self.eval(x,quad,fast)
        y=z[self.ix]
        return z[0,0],z[0,1:],y[:,0]-self.target(),y[:,1:]
def offset(x,t):
    y=x.copy();y[1:]+=S*t;return y
def dense_solve(A,b):
    a=np.array(A,float)
    x=np.linalg.solve(a,np.array(b,float)).astype(T)
    for r in range(2):x+=np.linalg.solve(a,np.array(b-A@x,float)).astype(T)
    return x
def multipliers(g,A):
    return np.linalg.lstsq(A.T.astype(float),g.astype(float),rcond=None)[0].astype(T)
def smoke(key):
    cfg=read(key);model=Local(cfg);x=model.origin
    for n,m,fast in [(6,20,True),(10,32,True),(16,64,False)]:
        t=time.monotonic()
        z=model.eval(x,(n,m),fast);v=z[model.ix];g=z[0,1:];A=v[:,1:]
        lam=multipliers(g,A)
        print(key,n,m,fast,'seconds',time.monotonic()-t,'score',z[0,0]/625,'rms',np.sqrt(z[0,0]),flush=True)
        print('contacts',v[:,0],'target',model.target(),'maxerr',abs(v[:,0]-model.target()).max(),flush=True)
        print('lambda',lam,'stationarity',np.linalg.norm(g-lam@A),flush=True)
        print('radii',z[28:,0],flush=True)
    report=json.loads(Path('models/'+key+'.report.json').read_text())
    print('official',report['score'])
    print('clear delta',z[28:,0]-np.array([q['clear_radius_mm']for q in report['prescription']['surfaces']]))
if __name__=='__main__' and sys.argv[1]=='build':build()
if __name__=='__main__' and sys.argv[1]=='smoke':smoke(*sys.argv[2:])

def hessian(model,x,lam,h=2.5e-5,quad=(10,32),fast=True):
    # Centered differences of analytic gradients in scaled coordinates.
    def lag(z):
        _,grad,_,a=model.sample(z,quad,fast)
        return grad-lam@a
    step=np.eye(len(S),dtype=T)*T(h)
    f=np.array([(lag(offset(x,d))-lag(offset(x,-d)))/(2*T(h))for d in step])
    return (f+f.T)/2
def eiginfo(H,A):
    U=null_space(A.astype(float)).astype(T)
    Hr=U.T@H@U
    return np.linalg.eigvalsh(Hr.astype(float)),U,Hr
def kkt(H,A):
    return np.block([[H,-A.T],[-A,np.zeros((len(A),len(A)),dtype=T)]])
def vmax(a):return float(np.max(abs(a),initial=T(0)))
def linearized(H,A,grad,lam,error):
    return dense_solve(kkt(H,A),np.r_[-grad+lam@A,error])
def plain(a):return np.asarray(a,float).tolist()
def primaldual(model,x,lam,H,maxiter=6,quad=(16,64),fast=False):
    history=[]
    for it in range(maxiter+1):
        obj,g,sl,A=model.sample(x,quad,fast)
        station=g-lam@A
        correction=linearized(H,A,g,lam,sl)
        row=dict(step=it,score=float(obj/625),value_um2=float(obj),stationarity_inf=vmax(station),
                 primal_inf=vmax(sl),complementarity_inf=vmax(sl*lam),dual_violation=max(0.,-float(lam.min())),
                 dx_inf=vmax(correction[:N]),dl_inf=vmax(correction[N:]),multipliers=plain(lam))
        print('kkt',it,'%.17g'%row['score'],'primal %.2e'%row['primal_inf'],'dual %.2e'%row['stationarity_inf'],
              'duality %.2e'%row['complementarity_inf'],'correction %.3g'%row['dx_inf'],flush=True)
        history.append(row)
        assert row['dx_inf']<.1
        if it>=maxiter or (row['dx_inf']<1e-11 and row['stationarity_inf']<1e-9 and row['primal_inf']<2e-15):break
        x=offset(x,correction[:N]);lam=lam+correction[N:]
    return x,lam,history
def setup(src='f4b',reserve=1.e-10,gap=1.e-10,rim=1.e-9):
    cfg=read(src)
    cfg.update(reserve=reserve,gap=gap,rim_scale=1.,rim_extra=rim,fno=4.08-reserve*.1)
    return cfg
def update(cfg,x,model):
    z=model.eval(x)
    o=cfg.copy();p=o['z']
    o.update(efl=float(x[24]),fno=float(x[25]),z=plain(np.r_[x[:23],T(p[23]),x[23]]),grid=16,
             proxy_um=float(np.sqrt(z[0,0])),margin=float(np.min(z[model.ix,0]-model.target())))
    return o
def solve(src='f4b',dest='f4c',reserve='1e-10',gap='1e-10',rim='1e-9'):
    cfg=setup(src,float(reserve),float(gap),float(rim))
    assert dest.startswith('f4') and not path(dest).exists()
    model=Local(cfg);x=model.origin
    v,g,s,A=model.sample(x);lam=multipliers(g,A)
    print('initial',v/625,'lambda',plain(lam),'slack',plain(s))
    H1=hessian(model,x,lam,4.e-5)
    H2=hessian(model,x,lam,2.e-5)
    H=(4*H2-H1)/3
    ev,U,Hred=eiginfo(H,A)
    print('eigen',ev,'diff2',np.linalg.norm((U.T@(H2-H1)@U).astype(float),ord=2))
    y,l,rows=primaldual(model,x,lam,H)
    z=model.eval(y);big=model.eval(y,(32,128))
    assert z[1:28,0].min()>=-2.e-15 and l.min()>0 and ev[0]>0
    print('score',z[0,0]/625,'dense',big[0,0]/625,'lambda',l,'contacts',z[model.ix,0])
    out=update(cfg,y,model)
    path(dest).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    rec=dict(source=src,key=dest,contact_names=model.names,target=plain(model.target()),
             initial=plain(x),final=[str(t)for t in y],coordinates_scale=plain(S),initial_multipliers=plain(lam),
             multipliers=dict(zip(model.names,plain(l))),iterations=rows,score=float(z[0,0]/625),
             dense=float(big[0,0]/625),primal_min=float(z[1:28,0].min()),slack_values=plain(z[1:28,0]),
             eval_counts=model.steps,eigenvalues_at_initial=plain(ev),source_hash=digest(path(src)),final_hash=digest(path(dest)))
    write(dest+'_kkt',rec)
    np.savez('runs/'+dest+'_kkt.npz',x=y,lambda_final=l,H=H,H1=H1,H2=H2,initial=x,before=lam,values=z)
if __name__=='__main__' and sys.argv[1]=='solve':solve(*sys.argv[2:])
