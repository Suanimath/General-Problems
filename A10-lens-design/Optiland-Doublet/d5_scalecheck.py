"""Final upper-focal boundary for a frozen-transfer material pair.
The algebraic scalar root is enclosed by exact rationals. Use all
9,216 rays with the *original* binary64 nodes of the locked evaluator.
"""
from d5_frame import *
from d5_mono import coeffs
from r3_scale import pack as poly,point as metrics
from dataclasses import dataclass
from fractions import Fraction as F
import r2_path as iv
@dataclass
class Rat:
    l:F
    r:F
    def __neg__(a):return Rat(-a.r,-a.l)
    def __add__(a,b):
        b=fix(b)
        return Rat(a.l+b.l,a.r+b.r)
    __radd__=__add__
    def __sub__(a,b):return a+(-fix(b))
    def __rsub__(a,b):return (-a)+b
    def __mul__(a,b):
        b=fix(b);w=(a.l*b.l,a.l*b.r,a.r*b.l,a.r*b.r)
        return Rat(min(w),max(w))
    __rmul__=__mul__
    def inverse(a):
        assert a.l*a.r>0
        return Rat(1/a.r,1/a.l)
    def __truediv__(a,b):return a*fix(b).inverse()
    def __rtruediv__(a,b):return a.inverse()*b
    def out(a):
        x,y=float(a.l),float(a.r)
        if F(x)>a.l:x=float(np.nextafter(x,-np.inf))
        if F(y)<a.r:y=float(np.nextafter(y,np.inf))
        assert F(x)<=a.l<=a.r<=F(y)
        return [x,y]
def fix(x):return x if isinstance(x,Rat) else Rat(F(x),F(x))
def isolate(P,indices,f=101,off=0,raw=False):
    B,b,u,v,Z,U,A,d,ell,_=coeffs(P,F('1.425'),F('2.203'))
    a,N,c=map(F,G[indices[0]]);h,M,l=map(F,G[indices[1]])
    V2=(M-1)/(h-l)
    q=V2*(a-c)/(N-1)
    Z*=V2;U*=V2
    assert q>1
    def profile(t):
        r=b-v*t;H=B-u*t;x=(H-1)/r
        J=q*(u*H-r*x*x/N)-Z-B*(u+1)
        T=q*(-t*u+x*(t-b)/N)+b*Z-B*U
        return J*(T+d/M)+d*T,x,r,J,T
    L,R=F(0),b/v
    assert profile(L)[0]>0
    for _ in range(116):
        C=(L+R)/2
        if profile(C)[0]>0:L=C
        else:R=C
    assert profile(L)[0]>0 and profile(R)[0]<0
    t=Rat(L,R)
    _,x,r,J,T=profile(t)
    z=J/T;k=T*T/(T+J/M)
    assert T.l>ell and k.l>0 and r.l>0
    assert (B+k*z).l<=A<=(B+k*z).r
    lens=[-x/((N-1)*f),(v-1)/(r*(N-1)*f),(u-z)/((M-1)*B*f),-(z+1)/((M-1)*A*f),
          r*N*f,t*f,k*M*f,fix(A*f+F(off))]
    if raw:return lens,[str(L),str(R)]
    data=np.array([t.out()for t in lens])
    return data,[str(L),str(R)]
@lru_cache(None)
def runtime():
    code=r"""
#include "r3_scale.cpp"
extern "C" int full5(const double*coords,const double*glass,const double*ang,const double*nodes,
                           int count,const double*domain,double*out){
    using namespace homothetic;
    try{
        System sys;double spec[8]={1.,1.,1.,1.,1.,1.,1.,1.};
        sys.init(spec,glass,ang,nodes,count);
        for(int j=0;j<4;j++){
            sys.c[j]=I(coords[2*j],coords[2*j+1]);
            sys.t[j]=I(coords[8+2*j],coords[9+2*j]);
        }
        T m[3];sys.moments(I(domain[0],domain[1]),m);
        int z=0;
        for(const T &x:m)for(const I&v:x.a){
            out[z++]=v.a;out[z++]=v.b;
        }
        return z;
    }catch(Invalid&){return 0;}
}
"""
    # Lower-bound the variance about any common centroid, accounting
    # for the exact sum of binary quadrature weights.
    base=Path('r3_scale.cpp').read_text()
    assert base.count('I a=inv(I(3.));')==1
    base=base.replace('I a=inv(I(3.));','I W;for(int i=0;i<count;i++)W=W+I(nodes[3*i+2]); I a=inv(I(3.)*W);')
    code=code.replace('#include "r3_scale.cpp"',base)
    key=hashlib.sha256(code.encode()+Path('r2_enclose.cpp').read_bytes()).hexdigest()
    dst=Path('runs/d5_similarity_'+key[:14]+'.so')
    if not dst.exists():
        tmp=dst.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++','-std=c++17','-fno-fast-math','-ffp-contract=off','-O3','-fPIC',
                         '-shared','-I.','-x','c++','-','-o',str(tmp)],input=code.encode(),check=True)
        tmp.replace(dst)
    fn=ct.CDLL(str(dst)).full5
    fn.argtypes=[ct.c_void_p]*4+[ct.c_int,ct.c_void_p,ct.c_void_p];fn.restype=ct.c_int
    return fn,key
def tools(P,indices,f=101):
    # Choose an arbitrary conditioning plane near the Gaussian image.
    q,g=isolate(P,indices,f,0)
    x,i,slot=load('d5_bestApex')
    off=(-.07 if list(i)==list(indices) else 0.)
    q,g=isolate(P,indices,f,off)
    pts,rad,angles=pupil()
    gl=np.ascontiguousarray(G[indices],float);a=[q,gl,angles,pts]
    assert all(x.flags.c_contiguous and x.dtype==float for x in a)
    fn,key=runtime()
    def calc(r):
        dom=np.array(r.pair());out=np.zeros((3,7,2))
        n=fn(*(v.ctypes.data for v in a),len(pts),dom.ctypes.data,out.ctypes.data)
        if n==0:return None
        assert n==out.size and np.isfinite(out).all()
        return iv.Interval(out[:,:,0],out[:,:,1])
    return calc,dict(index=indices.tolist(),pair=pair(indices),coordinates=q.tolist(),gap=g,offset=off,
          program=key,quadrature=digest(pts))
def certify(P,indices,pieces=2,split=96,fref=101):
    t=time.monotonic()
    fn,log=tools(P,indices,fref)
    f=iv.box(float(fref))
    rows=[]
    for r in (iv.box(1.),f/99.):
        v=fn(r)
        if v is None:return {**log,'status':'endpoint missing'}
        rows.append(metrics(f,r,v[:,0],v[:,1]))
    log['ends']=rows
    print(pair(indices),'ends',rows[0]['score'],rows[-1]['score'],flush=True)
    strokes=[]
    edges=np.linspace(1.,(f/99.).h,pieces+1)
    assert edges[0]<=1. and F(float(edges[-1]))>=F(101,99) and fref==101
    for l,h in zip(edges,edges[1:]):
        mid=iv.box(float(.5*(l+h)))
        center=fn(mid);wide=fn(iv.Interval(l,h))
        if center is None or wide is None:return {**log,'status':'wide missing'}
        boxes=np.linspace(l,h,split+1);vals=[]
        for a,b in zip(boxes,boxes[1:]):
            r=iv.Interval(a,b)
            p,q=poly(center,wide,r-mid)
            m=metrics(f,r,p,q)
            if m is None:return {**log,'status':'unstable'}
            vals.append(m)
        bound={k:[min(y[k][0]for y in vals),max(y[k][1]for y in vals)]for k in vals[0]}
        bound.update(rho=[float(l),float(h)],coefficients=np.stack([center.l,center.h],axis=-1).tolist(),
                     remainder=np.stack([wide.l[:,6],wide.h[:,6]],axis=-1).tolist())
        strokes.append(bound)
    decreasing=max(s['slope_per_mm'][1] for s in strokes)<0.
    increasing=min(s['slope_per_mm'][0] for s in strokes)>0.
    lower=rows[0]['score'][0] if decreasing else rows[-1]['score'][0] if increasing else min(s['score'][0]for s in strokes)
    log.update(segments=strokes,lower=lower,decreasing=bool(decreasing),increasing=bool(increasing),elapsed=time.monotonic()-t,
         split=split,status='ok',clears=bool(lower>.00430057285))
    print('lower',lower,'decreasing',decreasing,'slopes',[row['slope_per_mm']for row in strokes],round(log['elapsed'],2),flush=True)
    return log
def run(tag='d5_scalecheck',key='base',pieces='1',split='96',idx='d5_mono'):
    P,cat,j=materials(idx)
    ids=[j]if key=='base'else (np.unique(np.load('runs/'+key+'.npz')['ids']).tolist()if not key.isdigit()else [int(key)])
    results=[]
    for i in ids:
        res=certify(P,cat[i],int(pieces),int(split))
        results.append(dict(id=i,**res))
        out=dict(src=key,tag=tag,frame=idx,anchor=j,ids=ids,results=results,
             all_pass=bool(len(results)==len(ids)and all(row.get('clears',False)for row in results)))
        Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])

