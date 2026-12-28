"""Proposal ablation indexed by common random numbers. The same number
of direction trials and the same real prescriptions per trial are allowed."""
from r3_gapwindow import *


@lru_cache(None)
def color():
    with tempfile.TemporaryDirectory()as t:
        so=Path(t)/'steer.so'
        command=['g++','-std=c++17','-shared','-O3','-fPIC','-fno-fast-math','-ffp-contract=off','-o',str(so),'-x','c++','-']
        text=Path('r3_meritpath.cpp').read_text()+Path('r3_dispersion.cpp').read_text()
        subprocess.run(command,input=text.encode(),check=True)
        f=ct.CDLL(str(so));v=ct.c_void_p
        f.steer.argtypes=[v,v,v,ct.c_int,v,v,ct.c_int];f.steer.restype=None
    return f


def aim(g,par,s,mode):
    z=par.copy();d=np.zeros((len(z),8));c=np.zeros(len(z),np.int32)
    if mode:
        args=g,z,s
        assert all(a.flags.c_contiguous and a.dtype==np.float64 for a in args)
        color().steer(*[a.ctypes.data for a in args],len(z),d.ctypes.data,c.ctypes.data,mode)
    return z,c,d


def verify(g,z,d,c):
    a=np.flatnonzero(c)
    residual=[]
    for i in a[::max(1,len(a)//103)]:
        n,D=media(g[i]);rho,f=z[i,:2]
        p=np.r_[z[i,2:5]*rho/f,(z[i,6]-rho)/f]
        try:w,k,b=sphere(n,p)
        except AssertionError:continue
        J,*_=rows(n,D,rho,z[i,5],p,w,b)
        residual.append(abs(J[1]@np.r_[1.,d[i,:3]*f]-z[i,8]))
    return max(residual,default=0.)


def run(tag='r3disp',power=16):
    start=time.monotonic();src=reference()
    results=[];raw={}
    for side in (0,1):
        U=qmc.Sobol(d=9,seed=8211+side).random_base2(power)
        p=src[(U[:,8]*len(src)).astype(int)]
        if side:p=p[:,::-1].copy()
        g=G[p];s=np.random.default_rng(341551+side).random((len(p),4))
        for mode in range(3):
            par=choice(U,side,mode)
            for a in range(3):
                z,c,d=aim(g,par,s,a)
                res=verify(g,z,d,c)
                assert a!=2 or res<1.e-11
                y,dbg,cnt=generate(g,z)
                i,k=np.where(np.arange(3)[None,:]<cnt[:,None])
                val=y[i,k]
                scores=[]
                for j in range(len(i)):
                    r,v,_=measure(val[j,:9].copy(),p[i[j]],10,1,0.)
                    if np.isfinite(r)and np.isfinite(v)and v<=1.e-7:scores.append((float((r/20.)**2),int(j)))
                name='o%dm%da%d'%(side,mode,a)
                print(name,c.sum(),len(i),len(scores),min(scores,default=None),'err',res)
                raw.update({name+'_pair':p[i],name+'_z':val,name+'_param':z[i],name+'_index':i})
                results.append(dict(name=name,order=side,mode=mode,aim=a,proposed=len(p),steered=int(c.sum()),
                    error=res,roots=len(i),physical=len(scores),best=sorted(scores)[:10]))
    path=Path('runs/'+tag+'.npz')
    np.savez_compressed(path,**raw)
    doc=dict(rows=results,wall=time.monotonic()-start,file=hashlib.sha256(path.read_bytes()).hexdigest())
    for j in range(3):print(j,[sum(row[k]for row in results if row['aim']==j)for k in ('proposed','steered','roots','physical')])
    path.with_suffix('.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':run(*sys.argv[1:2],*map(int,sys.argv[2:3]))

