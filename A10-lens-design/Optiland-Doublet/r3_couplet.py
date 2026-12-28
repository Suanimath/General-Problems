"""Real skew-ray tests of the two-interface formula. Compare separate
and fused invariant transport with a direct Cartesian computation."""
from r3_shell import *
from r3_glass import pupil
from r3_stationary import exact
from r3_pencil import data,para
import r2_path as iv


def text():
    h=Path('r2_enclose.cpp').read_text().split('struct J {')[0]
    return h+'''
#define DX inline
inline double sq(double x){return x*x;}
inline double root(double x){return sqrt(x);}
inline bool pos(double x){return x>0.;}
inline bool pos(I x){return x.a>0.;}
inline I sq(I x){return {x.b<0. ? lo(x.b*x.b):x.a>0.?lo(x.a*x.a):0.,hi(x.mag()*x.mag())};}
'''+Path('r3_couplet.cpp').read_text()+'''
template<class T> T get(const double*p);
template<> I get<I>(const double*p){return {p[0],p[1]};}
template<> double get<double>(const double*p){return .5*(p[0]+p[1]);}
template<class T>void put(T u,double*&p);
template<>void put(I u,double*&p){*(p++)=u.a;*(p++)=u.b;}
template<>void put(double u,double*&p){*(p++)=u;*(p++)=u;}

template <class T>
int run(const double*x,const double*s,const double*rays,const double*angles,int N,int join,double*dest){
    T c[4],t[3],f=get<T>(x+14),delta=get<T>(x+12);
    T a(1.),v(0.),ne[5]={T(1.),T(s[1]),T(1.),T(s[4]),T(1.)};
    for(int j=0;j<3;j++){
        c[j]=get<T>(x+2*j);t[j]=get<T>(x+2*j+6);
        v=v-(ne[j+1]-ne[j])*c[j]*a;a=a+t[j]*v/ne[j+1];
    }
    c[3]=(v+T(1.)/f)/((T(1.)-ne[3])*a);
    for(int j=0;j<3;j++)for(int k=0;k<3;k++)for(int i=0;i<N;i++){
        couplet::Path<T> path;
        couplet::V<T> image,ray={T(6.25)*T(rays[3*i]),T(6.25)*T(rays[3*i+1])};
        T si=get<T>(angles+4*j),co=get<T>(angles+4*j+2);
        if(!path.trace({T(s[k]),ne[1]},{T(s[3+k]),ne[3]},c,t,f,delta,ray,si,co,join,image))return 0;
        put(image.x,dest);put(image.y,dest);
    }
    return 1;
}
}
extern "C" int apply(const double*x,const double*s,const double*rays,const double*ang,int N,int mode,double*dest){
    try {if(mode<2)return run<double>(x,s,rays,ang,N,mode,dest);
         return run<I>(x,s,rays,ang,N,mode-2,dest);}
    catch(Invalid&){return 0;}
}
'''


@lru_cache(None)
def host():
    with tempfile.TemporaryDirectory()as tmp:
        so=Path(tmp)/'combined.so'
        src=text()
        subprocess.run(['g++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off',
          '-shared','-fPIC','-x','c++','-','-o',str(so)],input=src.encode(),check=True)
        m=ct.CDLL(str(so));v=ct.c_void_p
        m.apply.argtypes=[v,v,v,v,ct.c_int,ct.c_int,v];m.apply.restype=ct.c_int
    return m


def run_cpu(box,g,nodes,a,mode):
    inp=(box,g,nodes,a)
    assert all(v.flags.c_contiguous and v.dtype==np.float64 for v in inp)
    y=np.empty((3,3,len(nodes),2,2))
    assert host().apply(*[p.ctypes.data for p in inp],len(nodes),mode,y.ctypes.data)==1
    assert np.isfinite(y).all() and np.all(y[...,1]>=y[...,0])
    return y


def check(key,nodes,a):
    d=report(key);z=exact(d)
    box=np.array([iv.bracket(q).pair() for q in z])
    c,t,g=data(key)
    L=np.longdouble
    assert np.finfo(L).nmant>=63
    c=1/np.array([s['radius_mm']for s in d['prescription']['surfaces'][1:]],dtype=L)
    t=t.astype(L);G0=g.astype(L)
    p=np.array([[0,np.sin(j*np.arccos(L(-1))/120)]for j in range(3)],dtype=L)[:,None,None,:]
    X=action(c,t,G0,L(6.25)*nodes.astype(L)[None,None,:,:2],p)[0]
    f=para(c,t,G0)[3]
    u=X-p*f
    err=[];width=[]
    for mode in range(4):
        v=run_cpu(box,g,nodes,a,mode)
        e=float(np.max(np.maximum(v[...,0]-u,u-v[...,1])))
        err.append(e);width.append(float(np.max(v[...,1]-v[...,0])))
        assert e<(5.e-11 if mode<2 else 2.e-14)
    return dict(key=key,errors=err,widths=width)


def test(tag='r3couplet'):
    a,_,ang=pupil();out=[]
    for d in read('runs/r3lastangle.json'):
        nodes=a if d['key']=='r3focus' else a[::31].copy()
        result=check(d['key'],nodes,ang)
        print(result['key'],result['errors'],result['widths'][2:])
        result['count']=len(nodes)*9
        out.append(result)
    doc=dict(hash=sha256(text().encode()).hexdigest(),samples=sum(k['count']for k in out),
       err=np.max([k['errors']for k in out],axis=0).tolist(),results=out)
    print('total',doc['samples'],doc['err'])
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':test(*sys.argv[1:])

