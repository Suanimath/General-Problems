"""Exact entrance correction for a physical spherical first-surface stop."""
from r3_shell import *
from base import measure


def substitute(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)


def core():
    raw=Path('r3_shell.cpp').read_text()
    raw=substitute(raw,'// path measures',r'''
        // Rays are indexed by their transverse position on the first sphere.
        double R0=position.x*position.x+position.y*position.y;
        if(!(c[0]*c[0]*R0<1.-1.e-10))return false;
        position.y-=(si/co)*c[0]*R0/(1.+sqrt(1.-c[0]*c[0]*R0));
        // path measures''')
    old='res[k+1]=.5*dot(Y,Y)*dK+e.K*dot(B,Y);'
    # dX_i/dq_y at fixed entrance momentum equals the y component of
    # d(incident momentum)/dP_i at fixed sensor position.
    return substitute(raw,old,old+'''
                if(!k)res[1]-=(si/co)*W.y*.5*dot(Y,Y)/N.z;''')


def source():
    raw=Path('r3_shell.cu').read_text()
    raw=substitute(raw,'low[7]={1.e-8,','low[7]={-1.e3,')
    return core()+'\n'+raw


@lru_cache(None)
def compiled():
    with tempfile.TemporaryDirectory()as t:
        lib=Path(t)/'curved.so'
        subprocess.run(['g++','-std=c++17','-fPIC','-shared','-O3','-ffp-contract=off','-fno-fast-math',
                        '-x','c++','-','-o',str(lib)],input=core().encode(),check=True)
        b=ct.CDLL(str(lib));v=ct.c_void_p
        b.twist.argtypes=[v,v,v,v,ct.c_int,v];b.twist.restype=ct.c_int
    return b


def values(x,g,nodes):
    n=len(nodes)
    a=[np.ascontiguousarray(y)for y in (x,g,nodes,angles())]
    assert all(y.dtype==np.float64 for y in a)
    z=np.zeros((3,3,n,2,9))
    if not compiled().twist(*[y.ctypes.data for y in a],n,z.ctypes.data):raise ValueError('failed ray')
    return z[...,:8].copy()


def forward(z,g,nodes):
    c,t,_=gaussian(z[None,:],g[None,:,:],100.+z[8],np)
    c,t=map(np.ravel,(c,t))
    # Direct refraction on the physical stop, followed by only three
    # intersections with a sphere. The first hit is fixed by construction.
    h=6.25*nodes[None,None,:,:2]
    r2=np.sum(h*h,axis=-1)
    normal=np.sqrt(1.-c[0]**2*r2)
    sag=c[0]*r2/(1.+normal)
    v=np.zeros((3,1,1,2))
    v[...,1]=angles()[:,0,None,None]
    w=angles()[:,1,None,None]
    nu=[1.,g[0,None,:,None],1.,g[1,None,:,None],1.]
    for j in range(4):
        n,m=nu[j:j+2]
        if j:
            a=w-c[j]*np.sum(h*v,axis=-1)
            H=np.sum(h*h,axis=-1)
            K=np.sqrt(a*a-n*n*c[j]*c[j]*H)
            length=c[j]*H/(a+K)
            h=h+length[...,None]*v
            sag=w*length;normal=1.-c[j]*sag
        q=w*normal-c[j]*np.sum(h*v,axis=-1)
        delta=m*m-n*n;J=delta/(q+np.sqrt(q*q+delta))
        v=v-(J*c[j])[...,None]*h;w=w+J*normal
        h=h+((t[j]-sag)/w)[...,None]*v
    return h


def check(tag='r3curvedCheck'):
    rows=[]
    for key in ['nominal','r3focus','r3match6_w0','r3split1','r3g61stop0','r2flint00']:
        z,i,s=load(key);g=G[i]
        for sign in (1.,0.,-1.):
            x=z.copy()
            # Include both signs and an exact plane in the differentiation test.
            x[0]*=sign
            if sign<=0.:
                # Reducing the first power changes heights in glass 2.
                x[1:3]*=.5;x[3]*=.35;x[5]*=.35
            n=grid(5)[0][1:-2].copy()
            a=values(x,g,n);rms=canonical(a,n)*1.e3
            val=float(np.linalg.norm(rms[:,0]))
            y=np.stack([forward(x,g,n)]+[forward(x+1.e-22j*t,g,n).imag*1.e22 for t in np.eye(9)[:7]],axis=-1)
            err=np.max(abs(a-y)/(1.+abs(y)),axis=(0,1,2,3))
            ref=measure(x,i,0,5,0.)[0]
            assert np.max(err)<1.e-9 and abs(val-ref)<1.e-7*(1.+ref),(key,err,val,ref)
            rows.append(dict(key=key,c0=x[0]/100.,sign=sign,rms=val,native_rms=float(ref),error=err.tolist()))
    result=dict(samples=len(rows)*9*512,maximum=max(max(r['error'])for r in rows),
                kernel=sha256(source().encode()).hexdigest(),cases=rows)
    print(result['samples'],result['maximum'])
    Path('runs/'+tag+'.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':check()

