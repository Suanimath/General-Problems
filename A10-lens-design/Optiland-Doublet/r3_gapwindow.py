"""Admissibility of real marginal-ray directions before cubic root solving.
Recover all closed-form gaps spreading first lengths over the projected band."""
from r3_meritpath import *
from scipy.stats import qmc


@lru_cache(None)
def kernel():
    with tempfile.TemporaryDirectory()as t:
        so=Path(t)/'interval.so'
        subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC','-ffp-contract=off','-fno-fast-math',
                      'r3_gapwindow.cpp','-o',str(so)],check=True)
        f=ct.CDLL(str(so));v=ct.c_void_p
        f.admissible.argtypes=[v,v,ct.c_int,v,v,ct.c_int];f.admissible.restype=None
    return f


def run_cpu(g,z,branch=0):
    assert g.shape==(len(z),2,3)and z.shape[1]==13 and g.flags.c_contiguous and z.flags.c_contiguous
    assert g.dtype==z.dtype==np.float64
    a=np.zeros((len(z),18));c=np.zeros(len(z),np.int32)
    kernel().admissible(g.ctypes.data,z.ctypes.data,len(z),a.ctypes.data,c.ctypes.data,branch)
    return a,c


def reference():
    P=read('runs/r3ordered.json');path=Path('runs/r3ordered.npz')
    assert P['file']==hashlib.sha256(path.read_bytes()).hexdigest()
    return np.load(path)['pairs']


def trial(g0,tag=0,mode=0,rho=6.25,eps=9.e-5):
    # Keep the identical 9D Sobol panel as the equality-based test.
    n=round(np.log2(len(g0)))
    u=qmc.Sobol(d=2,seed=1575+tag).random_base2(n)
    x=choice(g0,tag,mode,rho)
    if mode==1:x[:,7:]=0.
    return np.column_stack((x,np.full((len(x),2),eps),.001+.998*u))


def verify(g,x,out,cnt,at_most=500):
    ids=np.flatnonzero(cnt>0)
    if len(ids)>at_most:ids=ids[np.linspace(0,len(ids)-1,at_most).astype(int)]
    err=[]
    for j in ids:
        y=out[j];d=x[j];c,t=recover(y,g[j])
        n,D,f,p,w,k,b,L,target=forward(c,t,g[j],d[0])
        if not np.isfinite(p).all():continue
        error=[abs(f-d[1]),np.max(abs((d[1]/d[0])*p[:3]-d[2:5])),
                np.max(abs(target[:2]-d[5:7])),np.max(abs(target[2:]-y[15:17])),
                np.max(abs(L[:3]-y[[9,13,14]])/(1.+abs(L[:3])))]
        assert np.all(np.abs(y[15:17]-d[7:9])<=d[9:11]+1.e-9)
        assert max(error)<1.e-5,(j,error,c,t,d,y)
        err.append(error)
    assert len(err)==len(ids)
    return dict(verified=len(err),worst=np.max(err,axis=0).tolist()if len(err)else [])


def run(tag='r3windows',power=16):
    t=time.monotonic();rng=np.random.default_rng(761)
    P=reference();d=[];raw={}
    for side in (0,1):
        U=qmc.Sobol(d=9,seed=8211+side).random_base2(power)
        p=P[(U[:,8]*len(P)).astype(int)]
        if side:p=p[:,::-1].copy()
        g=G[p]
        for mode in (0,1,2):
            x=trial(U,side,mode)
            y,c=run_cpu(g,x)
            sel=np.flatnonzero(c>0);r=verify(g,x,y,c)
            name='o%dm%d'%(side,mode)
            codes={int(a):int(b)for a,b in zip(*np.unique(c,return_counts=True))}
            test=[]
            ids=rng.choice(sel,min(900,len(sel)),False)
            for j in ids:
                u,v,_=measure(y[j,:9].copy(),p[j],10,1,0.)
                if np.isfinite(u)and np.isfinite(v)and v<=1.e-7:test.append((float((u/20.)**2),int(j)))
            raw[name+'_pair']=p[sel];raw[name+'_z']=y[sel];raw[name+'_param']=x[sel];raw[name+'_index']=sel
            print(name,codes,'physical',len(test),'min',min(test,default=None),round(time.monotonic()-t,3))
            d.append(dict(order=side,mode=mode,n=len(c),counts=codes,roots=len(sel),sample=len(ids),
                     passed=len(test),best=sorted(test)[:10],**r))
    out=Path('runs/'+tag+'.npz')
    np.savez_compressed(out,**raw)
    h=hashlib.sha256(Path('r3_gapwindow.cpp').read_bytes()+Path('r3_meritpath.cpp').read_bytes()).hexdigest()
    doc=dict(results=d,wall=time.monotonic()-t,kernel=h,file=hashlib.sha256(out.read_bytes()).hexdigest())
    out.with_suffix('.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':run(*sys.argv[1:2],*map(int,sys.argv[2:3]))

