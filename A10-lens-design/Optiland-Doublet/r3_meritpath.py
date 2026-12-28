"""Compiled and independent straight-line inversion of a finite edge ray."""
from r3_aplanat import *
from r3_pencil import data
from r3_adjoint import gaussian
from base import measure
import tempfile,subprocess,ctypes as ct


@lru_cache(None)
def host():
    with tempfile.TemporaryDirectory()as td:
        so=Path(td)/'meritpath.so'
        subprocess.run(['g++','-fPIC','-shared','-O3','-std=c++17','-fno-fast-math','-ffp-contract=off',
                        'r3_meritpath.cpp','-o',str(so)],check=True)
        a=ct.CDLL(str(so));v=ct.c_void_p
        a.generate.argtypes=[v,v,ct.c_int,v,v,v,ct.c_int];a.generate.restype=None
    return a


def generate(g,par,mode=1):
    n=len(g);r=np.zeros((n,3,13));dbg=np.zeros((n,8));cnt=np.zeros(n,dtype=np.int32)
    assert par.shape==(n,9) and g.shape==(n,2,3)
    assert all(a.flags.c_contiguous and a.dtype==np.float64 for a in (par,g))
    host().generate(g.ctypes.data,par.ctypes.data,n,r.ctypes.data,dbg.ctypes.data,cnt.ctypes.data,mode)
    return r,dbg,cnt


def examples():
    d=read('runs/r3aplanat.json')
    refs=[];g=[];par=[]
    for u in d['tests']:
        k=u['key'];c,t,v=data(k);rho=u['rho']
        n,D,f,p,w,q,b,L,target=forward(c,t,v,rho)
        refs.append((k,c,t,L))
        g.append(v);par.append(np.r_[rho,f,p[:3]*(f/rho),target])
    return refs,np.stack(g),np.stack(par)


def recover(z,g):
    c,t,_=gaussian(z[None,:9],g[None,:,:],100.+z[8],np)
    return np.ravel(c),np.ravel(t)


def check(tag='r3mptest'):
    refs,g,params=examples();out,aux,n=generate(g,params,0)
    assert np.all(n>=1)
    records=[]
    for it,(key,c,t,L)in enumerate(refs):
        v=params[it];rho,f=v[:2]
        k=int(aux[it,6])-1
        exactj=L[k]/(L[k]+f)
        roots=out[it,:n[it]]
        best=np.argmin(abs(roots[:,9]-exactj))
        z=roots[best]
        C,T=recover(z,g[it])
        rel=np.max(abs(np.r_[c-C,t-T])/(1.+abs(np.r_[c,t])))
        assert rel<3.e-7 and abs(z[9]-exactj)<1.e-8,(key,z,rel,aux[it])
        values=[]
        for u in roots:
            A,B=recover(u,g[it])
            *_,q=forward(A,B,g[it],rho)
            values.append(float(np.max(abs(q-v[5:]))))
        records.append(dict(key=key,rho=float(rho),count=len(roots),selected=int(best),reconstruction=float(rel),
             residuals=values,cubic=aux[it,:4].tolist(),free=k,roots=roots.tolist()))
    d=dict(tests=records,ray_count=len(n),all_roots=int(n.sum()),source=hashlib.sha256(Path('r3_meritpath.cpp').read_bytes()).hexdigest(),
           reconstruction=max(q['reconstruction']for q in records),
           largest_residual=max(max(q['residuals'])for q in records))
    print('tests',len(n),'roots',d['all_roots'],'max',d['reconstruction'],d['largest_residual'])
    Path('runs/'+tag+'.json').write_text(json.dumps(d,indent=2)+'\n')


def choice(U,order,mode=0,rho=6.25,f=100.999997):
    # Low-discrepancy coordinates, independent of any glass in the catalogue.
    assert U.shape[1]>=8
    a,b,c,d,e,s,w,h=U[:,:8].T
    u=np.empty((len(U),9));u[:,0]=rho;u[:,1]=f
    u[:,2]=-(.12+.78*a)
    u[:,3]=(.4+3.6*b)*(-1 if order else 1)
    u[:,4]=-1.3+2.6*c
    u[:,5:]=0.
    if mode==1:
        # Error scales derived from ~2 um image error, n*sin(theta)~0.06,
        # and 3 degrees half field. Use both signs including zero.
        u[:,5]=(2*e-1.)*.0025
        u[:,6]=(2*s-1.)*.0030
        u[:,7]=(2*w-1.)*.00009
        u[:,8]=(2*h-1.)*.00009
    elif mode==2:
        key='r3match6_w4'if order else'r3match6_w0'
        u[:,5:]=forward(*data(key),rho)[-1]
    elif mode!=0:raise ValueError(mode)
    return u


def scout(tag='r3mpscout',power=16):
    from scipy.stats import qmc
    t=time.monotonic();rng=np.random.default_rng(761)
    design=read('runs/r3ordered.json');path=Path('runs/r3ordered.npz')
    assert design['file']==hashlib.sha256(path.read_bytes()).hexdigest()
    P=np.load(path)['pairs']
    d=[];raw={}
    for order in range(2):
        U=qmc.Sobol(d=9,seed=8211+order).random_base2(power)
        paired=P[(U[:,8]*len(P)).astype(int)]
        if order:paired=paired[:,::-1].copy()
        g=G[paired]
        for mode in range(3):
            x=choice(U,order,mode)
            y,dbg,cnt=generate(g,x)
            i,k=np.where(np.arange(3)[None,:]<cnt[:,None])
            ind=i;z=y[i,k]
            # Only for diagnostics, rank a fixed random subset of the
            # algebraic roots by a cheap physical ray grid.
            ids=rng.choice(len(i),min(900,len(i)),False)
            test=[]
            for j in ids:
                r,v,_=measure(z[j,:9].copy(),paired[i[j]],10,1,0.)
                if np.isfinite(r)and np.isfinite(v)and v<=1.e-7:test.append((float((r/20.)**2),int(j)))
            name='o%dm%d'%(order,mode)
            codes={int(a):int(b)for a,b in zip(*np.unique(cnt,return_counts=True))}
            print(name,len(cnt),codes,'physical',len(test),'min',min(test,default=None),round(time.monotonic()-t,2))
            if len(z):
                raw[name+'_pair']=paired[i];raw[name+'_z']=z;raw[name+'_param']=x[i]
            d.append(dict(order=order,mode=mode,n=len(cnt),counts=codes,roots=len(z),sample=len(ids),passed=len(test),best=sorted(test)[:10]))
    out=Path('runs/'+tag+'.npz')
    np.savez_compressed(out,**raw)
    doc=dict(results=d,wall=time.monotonic()-t,source=design['file'],file=hashlib.sha256(out.read_bytes()).hexdigest())
    out.with_suffix('.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':
    if len(sys.argv)>1:scout(*sys.argv[1:2],*map(int,sys.argv[2:]))
    else:check()

