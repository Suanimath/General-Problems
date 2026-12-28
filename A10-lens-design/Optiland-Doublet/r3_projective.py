"""Compute the shape Jacobian after eliminating shared detector position.

The last extra two reverse optical variations differentiate the Jacobian with
respect to the detector shift, without another forward surface intersection.
"""
from r3_shell import *


def source():
    z=Path('r3_shell.cpp').read_text()
    start=z.index('        for(int i=0;i<2;i++){')
    end=z.index('            #pragma unroll',start)
    return (z[:start]+'''        for(int i=0;i<4;i++){
            double*res=((i%2)==0?dx:dy)+(i>1?9:0);
            Vector W=(i%2)==0?Vector{1.,0.,-u.x/u.z}:Vector{0.,1.,-u.y/u.z};
            Vector B={0.,0.,0.};
            if(i>1){
                B=(-.1/u.z)*W;
                W={0.,0.,0.};
                res[0]=res[-2];
            }
'''+z[end:]).replace('p=data+18*','p=data+36*').replace('p,p+9))','p,p+18))')


@lru_cache(None)
def lib():
    with tempfile.TemporaryDirectory()as tmp:
        out=Path(tmp)/'pull.so'
        subprocess.run(['g++','-x','c++','-std=c++17','-ffp-contract=off','-fno-fast-math','-O3',
                        '-shared','-fPIC','-','-o',str(out)],input=source().encode(),check=True)
        m=ct.CDLL(str(out));h=ct.c_void_p
        m.twist.argtypes=[h,h,h,h,ct.c_int,h];m.twist.restype=ct.c_int
    return m


def paired(z,g,nodes):
    n=len(nodes);p=angles()
    v=np.empty((3,3,n,2,18))
    args=[z,g,nodes,p]
    assert all(q.flags.c_contiguous and q.dtype==np.float64 for q in args)
    assert lib().twist(*[q.ctypes.data for q in args],n,v.ctypes.data)
    assert np.array_equal(v[...,7],v[...,9])
    assert (v[...,16]==0.).all()
    return np.concatenate((v[...,:8],v[...,10:16]),axis=-1)


def model(z,g,parts):
    a=[]
    for j,u in enumerate(parts):
        w=paired(z,g,u)
        q=canonical(w[j:j+1],u)
        a.append(q)
    return np.vstack(a)*1.e3


def derivative(J):
    b=J[:,7];a=J[:,0]
    h=b@b;D=-(a@b)/h
    V=J[:,8:]
    R=a+D*b;M=J[:,1:7]+D*V
    DD=-(b@M+R@V)/h
    return D,R,M+np.outer(b,DD),DD


def verify(z,g,parts):
    J=model(z,g,parts)
    D,R,B,d=derivative(J)
    H=J.T@J
    M=H[1:7,1:7]+D*(H[1:7,8:]+H[8:,1:7])+D**2*H[8:,8:]
    p=H[1:7,7]+D*H[8:,7];e=H[8:,0]+D*H[8:,7]
    reduced=M+(np.outer(e,e)-np.outer(p,p))/H[7,7]
    grad=H[1:7,0]+D*(H[8:,0]+p)
    F=np.column_stack((R,B))
    norms=np.linalg.norm(F,axis=0)
    Q=F.T@F
    check=Q.copy()
    check[0,0]=H[0,0]+D*H[7,0]
    check[0,1:]=check[1:,0]=grad;check[1:,1:]=reduced
    corr=np.max(abs(check-Q)/np.outer(norms,norms))
    # Compare to the former linearization with the same trial focus.
    V=J[:,1:7];p0=V.T@J[:,7]
    old=V-np.outer(J[:,7],p0/H[7,7])
    drift=np.max(abs(R@(old-B))/norms[0]/norms[1:])
    jac=np.max(np.linalg.norm(old-B,axis=0)/norms[1:])
    # Fresh complex rays differentiated at each perturbation. Shift and
    # scaled variable 7 are independent here. The resulting sensor slope
    # is exactly affine, so there is no truncation in the focus direction.
    q=6.25*parts[0][None,None,:,:2]
    a=angles();p=np.column_stack((a[:,0]*0.,a[:,0]))[:,None,None,:]
    def spot(x):
        c,t,_=gaussian(x[None,:],g[None,:,:],100.+x[8],np)
        y,r,_,_=action(np.array(c).ravel(),np.array(t).ravel(),g,q,p)
        return canonical(y[...,None],parts[0])[:,0]*1.e3
    def projected(x):
        a=spot(x)
        b=spot(x+10.*np.eye(9)[6])-a
        delta=-10.*(a@b)/(b@b)
        return a+(delta/10.)*b,delta
    v0,d0=projected(z)
    comp=[projected(z+1.e-19j*t)for t in np.eye(9)[:6]]
    A=np.stack([x.imag/1.e-19 for x,y in comp],axis=1)
    w=np.array([y.imag/1.e-19 for x,y in comp])
    val=np.linalg.norm(v0-R)/norms[0]
    change=np.max(abs(w-d)/(1+abs(d)))
    diff=np.max(np.linalg.norm(B-A,axis=0)/norms[1:])
    assert max(diff,val,change)<5.e-8 and corr<1.e-8,(diff,val,change,corr)
    return dict(focus=D,complex=diff,position=val,sensitivity=change,normal=corr,
              gradient_drift=drift,jacobian_drift=jac,rms=np.linalg.norm(R))


def run(label='r3projective'):
    u=grid(5)[0][1:-2].copy();rows=[]
    for r in read('runs/r3lastangle.json'):
        x,p,s=load(r['key']);assert s==10
        g=G[p]
        a=paired(x,g,u);b=values(x,g,u)
        assert np.array_equal(a[...,:8],b)
        off=2.5
        y=x.copy();y[6]+=off
        w=values(y,g,u)
        rel=np.max(abs(w[...,1:7]-b[...,1:7]-off*a[...,8:])/(1.+abs(w[...,1:7])))
        assert rel<1.e-10,rel
        d=verify(y,g,[u]*3)
        assert abs(d['focus']+off)<100.
        d.update(key=r['key'],shift=off,affine=rel)
        print(d['key'],d['complex'],d['gradient_drift'],d['jacobian_drift'])
        rows.append(d)
    summary={k:float(max(r[k]for r in rows)) for k in ('complex','position','sensitivity','affine','normal','gradient_drift','jacobian_drift')}
    result=dict(rows=rows,source=sha256(source().encode()).hexdigest(),maximum=summary)
    print(summary)
    Path('runs/'+label+'.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

