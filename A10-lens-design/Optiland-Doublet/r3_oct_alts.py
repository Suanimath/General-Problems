"""Higher order completion on alternative glasses in the same 8D chart.
The first three curvatures, thicknesses and Gaussian defocus remain free;
each new glass pair has its own Gaussian fourth curvature and BFD.
"""
from r3_oct_proof import *
from r3_glass import catalog,G,names
from scipy.optimize import minimize


def alt_source(k):
    s,labels=source8(k)
    s=s.replace('inv(I(spec[j]))','I(spec[2*j],spec[2*j+1])')
    s=s.replace('I(spec[4+j])','I(spec[6+2*j],spec[7+2*j])')
    s=s.replace('f0=inv(dn*A/I(spec[3])-C);','f0=I(101.);')
    s=s.replace('I(spec[7])-A*f0','I(spec[12],spec[13])')
    assert s.count('spec[')==6 and 'f0=I(101.)' in s
    return s,labels


@lru_cache(None)
def compile_alt(k):
    code,labels=alt_source(k)
    with tempfile.TemporaryDirectory()as t:
        name=Path(t)/'alternate.so'
        subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-fno-fast-math','-shared','-fPIC',
                   '-x','c++','-','-o',str(name)],input=code.encode(),check=True)
        lib=ct.CDLL(str(name))
        lib.certify.argtypes=[ct.c_void_p]*6+[ct.c_int,ct.c_void_p]
        lib.certify.restype=ct.c_int
    return lib,labels,sha256(code.encode()).hexdigest()


def model(origin,pair,degree,scale='1',fscale=None):
    iv.REAL=np.float64
    d=read('runs/'+origin+'.json');cert=read('runs/'+origin+'_proof.json')
    assert d['key']=='r3focus' and cert['file_sha256']==sha256(Path('runs/'+origin+'.json').read_bytes()).hexdigest()
    assert d['frame'][-1]==[0.]*7+[1.]
    a,b=map(Q,cert['alpha'])
    r=Q(scale);s=Q(fscale or scale)
    assert 0<r<=1 and 0<s<=1
    extent=np.array([hi(Q(z)*a*r)for z in d['extent'][:7]]+[hi(Q(d['extent'][7])*b*s)])
    x0=exact(report(d['key']))[:7]
    x=np.array([iv.bracket(i).pair()for i in x0])
    for y,t in zip(x0,x):assert Q(t[0])<=y<=Q(t[1])
    g=G[pair];B=np.array(d['frame']);nodes,_,ang=pupil()
    lib,labels,digest=compile_alt(degree)
    raw=np.empty(2*len(labels)+1)
    args=[x,g,B,extent,ang,nodes]
    assert all(v.flags.c_contiguous and v.dtype==np.float64 for v in args)
    ret=lib.certify(*[v.ctypes.data for v in args],len(nodes),raw.ctypes.data)
    assert ret==len(raw) and np.isfinite(raw).all() and raw[-1]>=0.
    vals=raw[:-1].reshape(-1,2)
    assert np.all(vals[:,1]>=vals[:,0])
    return dict(origin=origin,degree=degree,scale=scale,focus_scale=fscale or scale,
              frame=d['frame'],coordinates=x.tolist(),f0=101.,extent=extent.tolist(),pair=pair.tolist(),
              glass=g.tolist(),source=digest,rays=9*len(nodes),bounds=vals.tolist(),exponents=labels,tail=raw[-1])


def quadratic(d):
    C=Q(0);g=[Q(0)]*8;M=[[Q(0)for i in range(8)]for j in range(8)]
    rem=Q(d['tail']);rd=Q(0)
    for k,v in zip(d['exponents'],d['bounds']):
        l,h=bounds(v);n=sum(k)
        if n==0:C=l
        elif n<3:
            mid=(l+h)/2;rd+=(h-l)/2
            if n==1:g[k.index(1)]=mid
            elif 2 in k:M[k.index(2)][k.index(2)]=mid
            else:
                i,j=[i for i,b in enumerate(k)if b]
                M[i][j]=M[j][i]=mid/2
        elif any(i%2 for i in k[:7]):rem+=max(-l,h)
        else:rem+=max(Q(0),h if k[7]%2 else -l)
    return C,g,M,rem,rd


def lower_model(d):
    c,g,M,rem,rd=quadratic(d)
    # Add minimal nonnegative diagonal shift to certify positivity, and
    # reserve 8*shift for its worst-case removal on the box.
    lam=min(np.linalg.eigvalsh(np.array(M,dtype=float)))
    shift=Q(0)
    for count in range(16):
        A=[[v+shift*(i==j)for j,v in enumerate(row)]for i,row in enumerate(M)]
        piv=positive(A)
        if piv:break
        shift=max(shift*2,Q(max(1.e-22,-lam*1.0000001)))
    assert piv
    H=np.array(A,dtype=float);b=np.array(g,dtype=float)
    factor=1./max(np.max(abs(b)),np.max(abs(H)),1.e-20)
    def loss(u):
        return ((u@H@u+b@u)*factor,(2*H@u+b)*factor)
    sol=minimize(loss,np.zeros(8),method='L-BFGS-B',jac=True,
        bounds=[(-1.,1.)]*7+[(-1.,0.)],options=dict(gtol=1.e-12,ftol=1.e-15,maxiter=150))
    x=list(map(Q,sol.x))
    val=c+dot(x,g)+form(x,A,x)
    G0=[a+2*dot(row,x)for a,row in zip(g,A)]
    rest=sum(min(t*(-1-z),t*((j<7)-z))for j,(t,z)in enumerate(zip(G0,x)))
    bound=val+rest-rem-rd-8*shift
    return dict(lower=lo(bound),center=float(c),stationary_parameter=list(map(float,x)),
             shift=hi(shift),higher=hi(rem),width=hi(rd),tangent=lo(rest),pivots=list(map(lo,piv)))


def run(tag='r3alta',origin='r3oct4t',k='2',s='1',*ids):
    P=catalog();start=time.monotonic()
    soft,hard=resource.getrlimit(resource.RLIMIT_STACK)
    if 0<soft<64*2**20:resource.setrlimit(resource.RLIMIT_STACK,(min(hard if hard>0 else 1<<30,64*2**20),hard))
    for h in (list(map(int,ids))or [473365,481331]):
        d=model(origin,P[h],int(k),s)
        d['id']=h;d['analysis']=q=lower_model(d)
        Path('runs/'+tag+'_'+str(h)+'.json').write_text(json.dumps(d,indent=2)+'\n')
        print(tag,h,[names[i]for i in P[h]],q['center'],q['lower'],q['higher'],q['shift'],time.monotonic()-start)


if __name__=='__main__':run(*sys.argv[1:])

