"""Fast reverse ray differentials for wavefront and log-amplitude on one cement.
No change to the submitted evaluator. Pixel lag interpolation uses complex OTFs.
"""
import numpy as np,os,sys,time,hashlib,ctypes as ct,contextlib,subprocess,fcntl
from functools import lru_cache
from pathlib import Path
import optimize,x4contact,x4corner
from optimize import D,cat,G,du_nodes,wl,grid
from discrete import compressed
from duty import pace
def geom(x,I,slot):
    assert slot==13 and len(x)in(35,59,83)
    N=len(x);Y=np.tile(x,(N+1,1)).astype(complex);Y[1:]+=1j*1.e-24*np.eye(N)
    E=Y[:,33];F=Y[:,34]
    c=Y[:,:16]*.01
    step=np.column_stack((Y[:,16:31],np.zeros(N+1)))
    P=np.empty((N+1,40+max(N-35,0)),complex)
    if N>35:
        t=Y[:,35:59].reshape(N+1,8,3);i=20./t[:,:,0];v=t[:,:,1]/50.;p=t[:,:,2]/1350.
        g=P[:,40:64].reshape(N+1,8,3)
        g[:,:,0]=i+(i-1.)*(p+.7*v);g[:,:,1]=i;g[:,:,2]=i+(i-1.)*(p-.3*v)
        if N==83:P[:,64:]=Y[:,59:]
        c*=np.repeat(.65/(i-1.),2,axis=1)
        step[:,:15:2]*=i/1.65
    else:i=np.broadcast_to(G[I,1],(N+1,8))
    A=C0=1.;B=C=0.
    prev=1.
    for k in range(16):
        m=i[:,k//2];power=(1-2*(k%2))*c[:,k]*(m-1.)
        C=C-power*A;C0=C0-power*B
        if k==5:a=A;b=B
        w=step[:,k]/(1. if k%2 else m)
        A=A+C*w;B=B+C0*w
    scale=-E*C
    step[:,15]=-A/C+.05*Y[:,32]
    c/=scale[:,None];step*=scale[:,None]
    P[:,:16]=c;P[:,16:32]=step
    X=0.;V=1.;prev=i[:,2]
    for k in range(5,16):
        m=i[:,k//2] if k%2==0 else 1.
        V=V-X*(m-prev)*c[:,k];X=X+step[:,k]*V/m;prev=m
    P[:,32]=a*E/(2*F);P[:,33]=.5;P[:,34]=scale;P[:,35]=a;P[:,36]=b*scale
    P[:,37]=E;P[:,38]=F;P[:,39]=-X/V
    return D(P[0].real.copy(),np.ascontiguousarray(P[1:].imag.T*1.e24))
@lru_cache(None)
def install():
    src=Path('w5_ray.h').read_bytes();h=hashlib.sha256(src).hexdigest()[:16]
    target=Path('runs/w5_reverse_'+h+'.so')
    with target.with_suffix('.lock').open('a') as file:
        fcntl.flock(file,fcntl.LOCK_EX)
        if not target.exists():
            tmp=target.with_suffix('.'+str(os.getpid())+'.so')
            subprocess.run(['g++','-x','c++','-std=c++17','-march=native','-O3','-shared','-fPIC','-fno-math-errno','-Wall','-Wextra','-','-o',str(tmp)],input=src,check=True)
            tmp.replace(target)
    a=ct.CDLL(str(target));a.w5trace.argtypes=[ct.c_int]+7*[ct.c_void_p];a.w5trace.restype=ct.c_int
    a.w5count.argtypes=[ct.c_void_p];a.w5count.restype=None
    return a
def counts():
    out=np.zeros(4,np.int64);install().w5count(out.ctypes.data)
    return out
@lru_cache(None)
def cuda():
    assert os.environ['DEVICE_RMS']=='gpu' and os.environ['NVIDIA_TF32_OVERRIDE']=='0'
    import cupy as cp
    cp.get_default_memory_pool().set_limit(size=1100*1024**2)
    return cp.RawKernel(Path('w5_ray.h').read_text(),'w5propagate',options=('--std=c++17','--fmad=false','--prec-sqrt=true','--prec-div=true'))
GPU_CALLS=[0,0]

def native(seq,device=False):
    a,n,alpha,chief,angle,pupil=map(lambda x:np.ascontiguousarray(x,float),seq)
    assert n.shape==alpha.shape==(3,16) and a.ndim==1 and len(a)>=40 and chief.shape==(4,3,6)
    assert angle.shape==(4,2) and pupil.shape[:2]==(4,3) and pupil.shape[-1]==2
    assert a[21]==0. and abs(a[6]-a[5])<1.e-12
    N=int(pupil.size//24);params=[a,n,alpha,chief,angle,pupil]
    if device:
        kernel=cuda()
        import cupy as cp
        pace(cp);X=[cp.asarray(t)for t in params]
        val=cp.empty((12*N,2,56),cp.float64);status=cp.empty(12*N,cp.int32)
        kernel(((12*N+63)//64,),(64,),tuple([np.int32(N)]+X+[val,status]))
        GPU_CALLS[0]+=12*N
        err=int(status.max())
        if err:
            GPU_CALLS[1]+=int((status!=0).sum())
            raise ArithmeticError(('rejected',err))
        val=val.get()
    else:
        val=np.empty((12*N,2,56))
        status=install().w5trace(N,*(q.ctypes.data for q in params+[val]))
        if status:raise ArithmeticError(('bad ray',status))
    return val.reshape(pupil.shape[:-1]+(2,56))

def otf(a,slot,indices,absorb,pr,fields,n,m,freq=20.,energy_weights=None):
    rays=pr[:,:,0,:6]
    sign=np.array([0.,1.])[:,None];coeff=1.-sign
    mt=pr[:,:,2,3]-pr[:,:,1,3];ms=pr[:,:,4,2]-pr[:,:,3,2]
    du=mt[:,:,None,None]*coeff+ms[:,:,None,None]*sign
    f=(freq*wl[None,:,None,None])/du
    N=int(os.getenv('WIDE_DISCRETE','0'));M=a.j.shape[1]
    if N:
        vx,vy,weights,deriv=compressed(f.v[...,0],N,n,m)
        w=D(weights,deriv[...,None]*f.j)
    else:
        along,across,w=du_nodes(f,n,m)
        S=np.array([-1.,1.])[:,None];x=along[:,:,:,None,:]+f[:,:,:,None,:]*S
        y=across[:,:,:,None,:]
        px=x*sign[:,None,:]+y*coeff[:,None,:];py=x*coeff[:,None,:]+y*sign[:,None,:]
        vx=px.v;vy=py.v
    pupil=np.stack((vx,vy),axis=-1)
    ang=np.deg2rad(fields)
    args=(a.v,indices,absorb,rays.v,np.column_stack((np.sin(ang),np.cos(ang))),pupil)
    raw=native(args,os.environ.get('W5_RAYS')=='gpu')
    z=np.zeros((4,3,55,M));z[:,:,:34]=a.j[:34]
    if len(a.v)>40:
        z[:,:,36:36+(len(a.v)-40)//3]=a.j[40:].reshape(-1,3,M).transpose(1,0,2)
    z[:,:,52:54]=rays.j[:,:,:2];z[:,:,54]=a.j[39]
    jac=(raw[...,1:].reshape(4,3,-1,55)@z).reshape(raw.shape[:-1]+(M,))
    if not N:
        jac+=raw[...,35,None]*px.j[...,None,:];jac+=raw[...,36,None]*py.j[...,None,:]


    h=D(raw[...,0],jac)
    p=(h[:,:,:,0,:,0]-h[:,:,:,1,:,0])*(2.*np.pi/wl[None,:,None,None])
    p=p-(rays[:,:,1]-rays[:,1:2,1])[:,:,None,None]*coeff*(2.*np.pi*freq)
    den=pr[:,:,5:,5];weights=grid(1)[1:-3,2] if energy_weights is None else energy_weights
    energy=((den*2.).exp()*weights).sum(2)[:,:,None,None]
    W=w*(h[:,:,:,0,:,1]+h[:,:,:,1,:,1]).exp()/energy/3.
    def reduce(h):return h.sum(3).sum(1)
    re=reduce(W*p.cos());im=reduce(W*p.sin());mag=(re*re+im*im).sqrt()
    phi=D(np.arctan2(im.v,re.v),(re.v[...,None]*im.j-im.v[...,None]*re.j)/(mag.v**2)[...,None])
    loss=1.-mag;area=1.-reduce(W)
    s=(W*2.*(loss+area)[:,None,:,None]).sqrt()*((p-phi[:,None,:,None])*.5).sin()
    return cat([area,s]),mag
@contextlib.contextmanager
def enabled():
    old=x4contact.geom,x4corner.geom,x4contact.otf
    x4contact.geom=x4corner.geom=geom;x4contact.otf=otf
    try:yield
    finally:x4contact.geom,x4corner.geom,x4contact.otf=old

def test(tag='w5adj'):
    from w5_cont import load_branch,Model,decode,export,merge,val,state,w5_stats,json
    w5_stats.install()
    results=[]
    gpu=os.getenv('DEVICE_RMS')=='gpu'
    for src in ['w5arc2','w5ac0','w5arc6']:
        ref,Y,I,free=load_branch(src)
        task=Model(ref,(),(),90,ds=.25);job=task.job
        cases=[decode(Y)[0]]
        if not free:cases.append(export(Y,I))
        for x in cases:
            if len(x)==35:
                from s4_exchanges import real
                from x4corner import SharedRows
                job,control=real(ref,decode(Y)[0],I,guard=1.,floor=.05,cap=.999954)
                job.__class__=SharedRows;job.split_cap=True
                assert np.allclose(control,x)
            z=merge(x)
            A=geom(z,job.I,13);B=optimize.geom(z,job.I,13)
            eg=np.max(abs(A.v-B.v));ej=np.max(abs(A.j-B.j))
            assert eg<1.e-11 and ej<1.e-8,(eg,ej)
            for lvl,n,m in [(0,4,5),(256,6,8)]:
                t=time.process_time();a,g,v=state(job,x,n,m,lvl);dt=time.process_time()-t
                for device in (['cpu','gpu'] if gpu else ['cpu']):
                    os.environ['W5_RAYS']=device
                    for rep in range(2):
                        tic=time.process_time();w0=time.monotonic()
                        with enabled():
                            b,q,w=state(job,x,n,m,lvl)
                        elapsed=time.process_time()-tic;wall=time.monotonic()-w0
                    scores=abs(val(a)-val(b));errors=np.max(abs(a.v-b.v))
                    h=np.setdiff1d(np.arange(len(x)),[41,42,43,65,66,67])
                    dq=np.max(abs(a.j[:,h]-b.j[:,h]))
                    de=np.max(abs(g.j[:,h]-q.j[:,h]))
                    dscore=np.max(abs(a.v@a.j[:,h]-b.v@b.j[:,h]))*.25
                    t=dict(src=src,M=len(x),device=device,grid=lvl,raw=val(a),ours=val(b),
                           dx=scores,res=errors,dJ=dq,dA=de,df=dscore,ref_cpu=dt,cpu=elapsed,wall=wall)
                    print('check',t,flush=True);results.append(t)
                    assert scores<1.e-10 and errors<1.e-8 and dq<1.e-6 and de<2.e-6 and dscore<1.e-8,t
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(results=results,gpu=GPU_CALLS,reverse_cpu=counts().tolist()),indent=1)+'\n')
if __name__=='__main__':test(*sys.argv[1:])

