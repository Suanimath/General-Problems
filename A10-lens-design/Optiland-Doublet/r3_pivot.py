"""Projection at fixed path lengths or in all six real ray coordinates."""
from r3_aimcolor import *
from base import evalcpu,NC


def source():
    return '\n'.join(Path(k).read_text()for k in ('r3_meritpath.cpp','r3_dispersion.cpp','r3_pivot.cpp'))


@lru_cache(None)
def module(src=None):
    with tempfile.TemporaryDirectory()as d:
        so=Path(d)/'piv.so'
        args=['g++','-O3','-std=c++17','-fno-fast-math','-ffp-contract=off','-shared','-fPIC','-x','c++','-','-o',str(so)]
        subprocess.run(args,input=(src or source()).encode(),check=True)
        t=ct.CDLL(str(so));v=ct.c_void_p
        t.pivots.argtypes=[v,v,v,ct.c_int,ct.c_int,ct.c_int,ct.c_int,v,v,v,v]
        t.pivots.restype=None
        return t


def pivot(g,par,rnd,mode=1,steps=10,length=None,src=None):
    N=len(par);z=par.copy();result=np.zeros((N,13));flag=np.zeros(N,dtype=np.int32);debug=np.zeros((N,22))
    L=np.zeros((N,3))if length is None else length.copy()
    assert g.shape==(N,2,3)and par.shape==(N,9)and rnd.shape==(N,4)and L.shape==(N,3)
    assert all(u.flags.c_contiguous and u.dtype==np.float64 for u in [g,z,rnd,L])
    addr=lambda *v:[u.ctypes.data for u in v]
    module(src).pivots(*addr(g,z,rnd),N,mode,steps,int(length is None),*addr(L,result,flag,debug))
    return z,L,result,flag,debug


def independent(g,t,z):
    # Complex-step derivative of the direct geometric expression. Compute
    # optical length from the segments including both the end plane terms.
    n,d=media(g);rho,f=z[:2]
    p=rho/f*np.r_[t[:3],z[6]/rho-1.]
    w=np.sqrt(n[1:]**2-p**2)
    dp=np.diff(np.r_[0.,p]);dw=np.diff(np.r_[1.,w])
    K=np.sign(np.diff(n))*np.sqrt(dp*dp+dw*dw)
    k=-dp/K;b=k/(1.+dw/K)
    Y=np.r_[rho,rho+np.cumsum(p[:3]*t[3:]*f)]
    L=np.r_[f*t[3:],(z[5]-Y[3])/p[3]]
    T=L*w-np.diff(np.r_[b*Y,0.])
    c=k/Y
    P=para(c,T,g)[3]
    W=b[0]*Y[0]+(n[1:]**2)@L-n[1:]@T-p[3]*z[5]
    return np.array([1.-f/P,d@(n[1:]*L-T)-z[8],W-z[7]])


def check(tag='r3pivotCheck'):
    refs,g,z=examples()
    L=np.array([v[3][:3]for v in refs])/z[:,1:2]
    zz=z.copy();zz[:,3]*=1.003
    _,_,_,_,J=pivot(g,zz,np.zeros((len(g),4)),2,1,L)
    differences=[]
    for q,u,t,w in zip(g,zz,L,J):
        x=np.r_[u[2:5],t]
        m=np.r_[.18,.5,.4,t*np.array([.28,.55,.32])]
        h=1.e-20
        delta=independent(q,x,u)-w[:3]
        j=np.stack([independent(q,x+1j*h*y,u).imag/h for y in np.diag(m)],axis=1)
        differences.append(np.r_[np.abs(delta),np.max(abs(j-w[4:].reshape(3,6)),axis=1)])
    err=np.max(differences,axis=0)
    print('derivative',err)
    assert np.max(err)<1.e-10
    reports=[]
    for mode in range(4):
        used,lens,y,flag,debug=pivot(g,zz,np.zeros((len(g),4)),mode,14,L)
        vals=[]
        for a in np.flatnonzero(flag==1):
            v=y[a];c,t=recover(v,g[a])
            *_,q=forward(c,t,g[a],z[a,0])
            vals.append(abs(np.r_[q[:2]-z[a,5:7],q[3]-z[a,8],q[2]-v[9]]))
        print(mode,len(vals),np.max(vals,axis=0))
        assert np.max(vals)<1.e-7
        reports.append(dict(mode=mode,returned=len(vals),max_error=np.max(vals,axis=0).tolist()))
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(inputs=len(z),derivative=err[3:].tolist(),
                kernel=hashlib.sha256(source().encode()).hexdigest(),checks=reports),indent=2)+'\n')


def compare(tag='r3pivotPilot',power=12):
    v=reference()
    results=[]
    for side in (0,1):
        U=qmc.Sobol(d=9,seed=8211+side).random_base2(power)
        p=v[(U[:,8]*len(v)).astype(int)]
        if side:p=p[:,::-1].copy()
        g=G[p];rnd=np.random.default_rng(341551+side).random((len(p),4))
        for law in (0,1,2):
            par=choice(U,side,law)
            for m in range(4):
                t=time.monotonic()
                z,L,rows,c,J=pivot(g,par,rnd,m,12)
                i=np.flatnonzero(c==1);elapsed=time.monotonic()-t
                if len(i):
                    xx=np.stack([evalcpu(rows[k,:9],p[k],10,1,0.)[0]for k in i])
                    scores=np.sum(xx[:,:-NC]**2,axis=1)*2500.
                    mask=(np.max(xx[:,-NC:],axis=1)<=1.e-7)&np.isfinite(scores)
                    u=np.flatnonzero(mask)
                else:u=[]
                best=float(np.min(scores[u]))if len(u)else None
                docs=dict(order=side,law=law,mode=m,size=len(c),roots=len(i),physical=len(u),steps=12,
                          histogram=np.bincount(c+4,minlength=6).tolist(),best=best,seconds=elapsed)
                print(side,law,m,len(i),len(u),best)
                results.append(docs)
    Path('runs/'+tag+'.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)==1:check()
    else:compare(*sys.argv[1:2],*map(int,sys.argv[2:3]))

