"""Test the two ray row models independently against direct intersection
and Snell refraction in long double. Real samples respect y=x u, including
x crossing zero. No image-plane intersection in the interval code is used
for the oracle's physical trace.
"""
from r3_exit_host import *
from r3_skew import step,scale,pz
from r3_affine import gauss
from hashlib import sha256

def src():
    return ('#define __noinline__\n'+Path('r3_box.cu').read_text().split('struct Camera')[0]+
        Path('r3_exit.cu').read_text().split('struct Sight')[0]+Path('r3_hinge.cu').read_text()+
        Path('r3_affbox.cu').read_text()+Path('r3_skewbox.cu').read_text().split('extern ')[0])


def host():
    query=r'''
extern "C" int rows(const double*prefix,const double*glass,const double*cache,const int*pair,
                    const double*ang,const double*rad,const double*nodes,int n,
                    const double*box,double*out,double*center){
    Rear r;
    r.l.data(cache,glass,pair);
    r.c=loadI(box);r.F=loadI(box+2);r.y=loadI(box+4);r.h=loadI(box+6);r.z=loadI(box+8);
    r.modes();AxisBox f;f.init(r);
    for(int j=0;j<5;j++){center[j]=f.mid[j].a;center[j+5]=f.half[j].a;}
    auto store=[](double*p,Row&row){
        for(int i=0;i<6;i++)storeI(p+2*i,row.col[i]);
        storeI(p+12,row.err);
    };
    for(int k=0;k<3;k++){
        for(int i=0;i<16;i++){
            AxisRay a;
            if(a.compute(r,f,k,i,rad)!=1)return 1;
            Row row;row.assemble(f,a.offset,a.drift,I(0.));row.col[5]=I(-1.);
            store(out+14*(16*k+i),row);
        }
        for(int j=0;j<2;j++)for(int i=0;i<n;i++){
            Incident v;SkewRay a;
            if(!v.init(prefix,glass,pair[0],k,nodes+3*i,ang+4*(j+1)))return 2;
            if(a.compute(r,f,k,v)!=1)return 3;
            for(int b=0;b<2;b++)store(out+14*(48+(((3*j+k)*n+i)*2+b)),a.row[b]);
        }
    }
    return 0;
}'''
    with tempfile.TemporaryDirectory() as td:
        file=Path(td)/'check.so'
        compile_host(src(),file,query)
        f=ct.CDLL(str(file)).rows
    f.argtypes=[ct.c_void_p]*7+[ct.c_int]+[ct.c_void_p]*3;f.restype=ct.c_int
    return f


LD=np.longdouble
def shape():
    x=exact(report('r3focus'))
    return [LD(v.numerator)/LD(v.denominator)for v in x]


def domain(pair,point,rate,gen):
    c,F,h,z=map(LD,point)
    front=shape()
    n,m=G[pair,1].astype(LD)
    b,R,d,_=gauss([*front[:2],c,LD(0)],front[3:6],(n,m))
    def build(c,F,h,z):
        x=((R+F/b)/(m-1)-c)/(1+(R-(m-1)*c)/(m*h))
        return np.array([c,F,x/h,h,z])
    ref=build(c,F,h,z)
    slope=LD((m-1)/m)
    if abs(h+d)<LD('.0001'):return
    width=np.array([min(.0013,.06*abs(h+d)/slope),.0001,min(.002,.06*abs(h+d),.1*h),.003],LD)*rate
    rnd=np.vstack([np.zeros(4),2*np.indices((2,2,2,2)).reshape(4,-1).T-1,
                   gen.uniform(-1.,1.,(14,4))])
    sample=np.array([build(*p)for p in point[None,:]+width[None,:]*rnd])
    w=np.max(abs(sample-ref),axis=0)+1.e-13
    limits=np.asarray(np.column_stack((ref-1.01*w,ref+1.01*w)),dtype=float)
    return limits,sample


def traced(pair,input,nodes):
    C,F,y,h,z=input
    xx=y*h
    nr=len(nodes)
    front=shape()
    c=[*front[:2],C,-xx]
    n,m=G[pair].astype(LD)
    b,R,d,E=gauss(c,[*front[3:5],1/h],(n[1],m[1]))
    assert abs(F-b*E)<1.e-16
    t=[*front[3:5],1/h,(z+(h+d)/E)/h]
    q=np.concatenate((pupil()[0][::64,:2],nodes[:,:2]))
    q=LD(6.25)*q[None,None,:,:].astype(LD)
    theta=LD(1.5)*np.arange(3,dtype=LD)*np.arccos(LD(-1))/180
    inp=np.stack((theta*0,np.sin(theta)),axis=-1)[:,None,None]
    P=inp
    med=[1.,n[None,:,None],1.,m[None,:,None],1.]
    for j in range(4):
        hit,sag,P=step(q,P,med[j],med[j+1],c[j])
        W=pz(P,med[j+1])
        q=hit+scale((t[j]-sag)/W,P)
    # Axis row is offset - z = -h W X / Pi. Skew row is h(X - s/F).
    first=-h*W[0,:,:16]*q[0,:,:16,0]/P[0,:,:16,0]
    field=h*(q[1:,:,16:]-inp[1:]/F)
    return np.r_[first.ravel(),field.ravel()]


def table():
    x=np.load('runs/r3frontbox.npz')
    assert np.array_equal(G[x['unique']],x['table'])
    return x['cache']


def check(f,inp,pair,coords,rate,rng,quick=False):
    D=domain(pair,coords,rate,rng)
    if D is None:return
    box,points=D
    prefix=arrays()[[0,1,3,4]].copy()
    canonical,rad,ang=pupil()
    count=12 if quick else 28
    nodes=canonical[rng.integers(0,len(canonical),count)].copy()
    out=np.zeros((48+12*count,7,2))
    center=np.zeros(10)
    args=(prefix,G,inp,pair,ang,rad,nodes,box,out,center)
    assert all(a.flags.c_contiguous for a in args)
    ptr=[a.ctypes.data for a in args]
    ok=f(*ptr[:7],count,*ptr[7:])
    if ok:return dict(skip=ok)
    x=out[:,:6].astype(LD)
    mid=x.mean(axis=2);err=(x[:,:,1]-x[:,:,0])/2
    low,high=out[:,6].astype(LD).T
    assert np.all(high>=low)
    center=center.astype(LD)
    excess=[-1.,-1.];maximum=[0.,0.];rateused=[0.,0.]
    for pt in points:
        t=np.r_[LD(1),(pt[:4]-center[:4])/center[5:9],pt[4]]
        assert np.max(abs(t[1:5]))<=1
        target=traced(pair,pt,nodes)
        delta=target-mid@t
        spread=err@abs(t)
        assert np.all(np.isfinite(delta))
        for j,L in enumerate((slice(None,48),slice(48,None))):
            violation=np.maximum(low-delta,delta-high)-spread
            excess[j]=max(excess[j],float(violation[L].max()))
            maximum[j]=max(maximum[j],float(np.max(abs(delta[L]))))
            rateused[j]=max(rateused[j],float(np.max((abs(delta)/(spread+np.maximum(abs(low),abs(high))+1.e-22))[L])))
    assert max(excess)<1.e-14,(excess,rate,coords)
    return dict(pair=pair.tolist(),box=box.tolist(),scale=rate,samples=len(points),
                coordinates=len(points)*len(out),excess=excess,raw=maximum,share=rateused)


def run(source='r3skewbox1',count=23):
    assert np.finfo(LD).nmant>=63
    f=host();inp=table()
    ref=load('r3focus')[1].astype(np.int32)
    candidates=np.load('runs/'+source+'.npz')
    n=len(candidates['ids'])
    rng=np.random.default_rng(813955)
    front=shape();key=np.array([front[2],1/front[7],1/front[5],front[6]/front[5]])
    points=[(ref,key)]
    b,R,_,_=gauss([*front[:3],0.],front[3:6],tuple(G[ref,1].astype(LD)))
    flat=key.copy();flat[0]=(R+flat[1]/b)/(LD(G[ref[1],1])-1)
    points.append((ref,flat))
    for j in rng.integers(0,n,count):
        p=candidates['pairs'][j]
        a=candidates['boxes'][j].mean(axis=-1)
        points.append((p,a[[0,1,3,4]].astype(LD)))
    records=[];skips=[]
    for pair,params in points:
        for step_size in [1.,.08,.00001]:
            d=check(f,inp,pair,params,step_size,rng)
            if not d or 'skip'in d:skips.append((pair.tolist(),step_size));continue
            records.append(d)
    assert len(records)>=.8*len(points)*3,skips
    stats=dict(source=source,completed=len(records),skips=skips,coordinates=sum(i['coordinates']for i in records),
           worst_excess=np.max([i['excess']for i in records],axis=0).tolist(),
           worst_relative=np.max([i['share']for i in records],axis=0).tolist())
    print(stats);stats['cases']=records
    Path('runs/r3hingecheck.json').write_text(json.dumps(stats,indent=2)+'\n')


if __name__=='__main__':run(*sys.argv[1:2],*map(int,sys.argv[2:]))

