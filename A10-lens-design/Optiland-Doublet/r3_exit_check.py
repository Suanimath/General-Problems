"""Regression of the exit transformation and Taylor contraction.
All test labels are physical F/d/C rays. Direct Snell uses actual intersections
and 80-bit arithmetic. It knows neither the angular formulas nor the derivatives.
"""
from r3_exit_host import *
from r3_skew import step,pz,scale,dot
from r3_pencil import data
from r3_lastangle import before


def make():
    # Expose the affine enclosure of each physical ray before block reduction.
    pieces=[Path('r3_box.cu').read_text().split('extern ')[0],
            Path('r3_exit.cu').read_text(),Path('r3_meridian.cu').read_text(),
            Path('r3_sensor.cu').read_text().split('DX I warp_sum')[0]]
    src='\n'.join(pieces)
    query=r'''
extern "C" int scalar(const double*shape,const double*glass,const int*pairs,int N,
        const double*ang,const double*nodes,const double*box,double*out){
    Exit e;
    int status=e.setup(shape,glass,pairs);
    if(status)return status;
    Frame f;f.init(e,loadI(box),loadI(box+2),loadI(box+4));
    for(int r=0;r<N;r++){
        int wave=r%3;I m=e.L.m[wave];
        double *z=out+26*r;
        InputRay ray;
        if(!ray.trace(e,wave,I(6.25)*I(nodes[2*r]),I(6.25)*I(nodes[2*r+1]),
                    loadI(ang+4*(r/3%3)),loadI(ang+4*(r/3%3)+2)))return -1;
        Lin U=f.angular(ray.p,ray.A),V=f.angular(ray.q,ray.B),Z=(-ray.L)*f.x;
        Angular a;
        int s=a.setup(f,U,V,Z,m);
        if(s!=1)return -2;
        Model W=a.out(f,ray.w,(-ray.p)*U-ray.q*V);
        I w=W.full(f.t,f.u);
        if(!(w.a>0.))return -3;
        Model P=a.out(f,ray.p,ray.w*U+ray.q*Z);
        Model R=a.out(f,ray.q,ray.w*V-ray.p*Z);
        Coeff x,y;
        terms(x,f,P,U,W,w,I(0.),I(0.));
        terms(y,f,R,V,W,w,I(0.),I(0.));
        I rows[13]={x.a,x.b,x.c,x.d,x.err,y.a,y.b,y.c,y.d,y.err,f.f0,f.y0,f.d0};
        for(int i=0;i<13;i++)storeI(z+2*i,rows[i]);
    }
    return 0;
}'''
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'check.so'
        compile_host(src,f,query)
        lib=ct.CDLL(str(f))
    fun=lib.scalar
    fun.argtypes=[ct.c_void_p]*3+[ct.c_int]+[ct.c_void_p]*4
    fun.restype=ct.c_int
    return fun


def exact_prefix():
    x=exact(report('r3focus'));c=x[:3];t=x[3:5]
    neg=0;positive=0;ext=[]
    for i in unique:
        n=Q(G[i,1]);s=(n-1)*c[0]
        a=1-t[0]*s/n
        p=s-(n-1)*a*c[1]
        b=a-p*t[1]
        assert a>0 and p<0 and b>0
        neg+=1;ext.append([float(z)for z in (a,p,b)])
    print('negative count',neg)
    assert (G[unique,0]>G[unique,1]).all() and (G[unique,1]>G[unique,2]).all()
    return dict(count=neg,extremes=np.array(ext).T[:,[0,-1]].tolist(),
                lo=np.min(ext,axis=0).tolist(),hi=np.max(ext,axis=0).tolist())


def check(fun,key,rng,spread,N=162,reps=18):
    X=arrays(key)
    i=load(key)[1].astype(np.int32)
    H=report(key)
    surfaces=H['prescription']['surfaces']
    f=H['constraints'][0]['value'];k=-1./surfaces[-1]['radius_mm']
    coord=np.array([1./f,surfaces[-2]['thickness_after_mm']*k,1.+k*surfaces[-1]['thickness_after_mm']])
    assert k>0.
    x=exact(H)
    dtype=np.longdouble
    cast=lambda z:dtype(z.numerator)/dtype(z.denominator)
    c,t=[cast(j)for j in x[:3]],[cast(j)for j in x[3:5]]
    med=[dtype(1),dtype(G[i[0],1]),dtype(1),dtype(G[i[1],1])]
    a,p=dtype(1),dtype(0)
    for j in range(3):
        p-=a*(med[j+1]-med[j])*c[j]
        if j<2:a+=t[j]*p/med[j+1]
    n=med[-1]
    width=np.array([.000106,.42,.023])*spread
    box=np.column_stack((coord-width,coord+width))
    nodes,_,angle=pupil()
    npnt=nodes[rng.integers(0,len(nodes),N),:2].copy()
    out=np.zeros((N,13,2))
    ptr=[a.ctypes.data for a in (X,G,i,angle,npnt,box,out)]
    assert all(v.flags.c_contiguous for v in (X,G,i,angle,npnt,box,out))
    status=fun(*ptr[:3],N,*ptr[3:])
    if status==-1:raise ValueError(key)
    if status and spread>.005:return dict(key=key,skip=status)
    assert status==0
    phase=dtype(1.5)*np.array(np.arange(N)//3%3,dtype=dtype)*np.arccos(dtype(-1))/dtype(180)
    P=np.stack((phase*0.,np.sin(phase)),axis=-1)
    Q0=dtype(6.25)*npnt.astype(dtype)
    n1,n2=G[i][:,np.arange(N)%3].astype(dtype)
    nmed=[dtype(1.),n1,dtype(1.),n2]
    for j in range(3):
        Y,z,P=step(Q0,P,nmed[j],nmed[j+1],c[j])
        Q0=Y+scale(((t[j]if j<2 else 0.)-z)/pz(P,nmed[j+1]),P)
    y=out[:,:10,:].reshape(N,2,5,2).astype(dtype)
    avg=y[:,:,:4,:].mean(axis=3)
    low=y[:,:,4,0];high=y[:,:,4,1]
    radius=np.max(abs(y[:,:,:4,:]-avg[...,None]),axis=-1)
    r=out[0,10:,0].astype(dtype)
    assert np.all(out[:,10:,:]==r[None,:,None])
    maximum=0.;raw=0.;share=0.;outside=0.
    corners=np.indices((2,2,2)).reshape(3,-1).T
    vs=np.vstack((r[None],box[np.arange(3),corners],rng.uniform(box[:,0],box[:,1],(reps,3))))
    for v in vs:
        F,eta,D=map(dtype,v)
        x=(p+F)/((n-1)*a)-eta*p/(n*a)
        u=eta/x;B=(D-1.)/x
        U=Q0+scale(u/pz(P,n2),P)
        T,h,R=step(U,P,n2,1.,-x)
        real=x*(T+scale((B-h)/pz(R,1.),R))
        arg=np.r_[dtype(1),v-r]
        diff=real-avg@arg
        span=radius@abs(arg)
        violation=np.maximum(low-diff,diff-high)-span
        maximum=max(maximum,float(np.max(violation)))
        raw=max(raw,float(np.max(abs(diff))))
        share=max(share,float(np.max(np.maximum(0.,abs(diff)-span)/(1.e-18+np.maximum(abs(low),abs(high))))))
        outside+=int(np.sum(violation>0.))
    assert maximum<1.e-15,(key,maximum,raw)
    return dict(key=key,spread=spread,rays=N,points=len(vs),components=N*len(vs)*2,
                envelope_excess=maximum,max_delta=raw,worst_ratio=share,outside=outside)


def run():
    ref=exact_prefix()
    test=make()
    names=['r3focus','r2flint00','r3split0','r3match6_w1','r3match6_w2','r2finite','r3ray_ideal']
    records=[];rng=np.random.default_rng(61303)
    for key in names:
        for width in (1.,.15,.004):
            row=check(test,key,rng,width)
            print(row);records.append(row)
    Path('runs/r3exit_check.json').write_text(json.dumps(dict(prefix=ref,cases=records),indent=2)+'\n')


if __name__=='__main__':run()

