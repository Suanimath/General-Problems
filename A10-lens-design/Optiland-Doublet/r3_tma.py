"""Joint centred first-order bounds with a uniform nonlinear remainder.
A test on the CPU estimates which ray identities give useful lower bounds.
The actual glass search runs with directed rounding on the GPU.
"""
from r3_charts import *
from r3_couplet import text
from r3_bend import small
import ctypes as ct, subprocess,tempfile


def coordinates(tag,scale='1',fscale=None):
    p=Path('runs/'+tag+'.json');d=read(p)
    pr=read(p.with_name(tag+'_proof.json'))
    assert pr['file_sha256']==digest(p.read_bytes()) and pr['key']==d['key']=='r3focus'
    x=exact(report('r3focus'))[:7]+[Q(101)]
    a,b=map(Q,pr['alpha'])
    s=Q(scale);r=Q(fscale or scale)
    assert 0<s<=1 and 0<r<=1
    w=[Q(v)*a*s for v in d['extent'][:7]]+[Q(d['extent'][-1])*b*r/2]
    out=np.empty((8,9,2))
    for j,(y,row)in enumerate(zip(x,d['frame'])):
        t=[Q(v)*u for v,u in zip(row,w)]
        for i,val in enumerate([y-t[7]]+t):
            out[j,i]=iv.bracket(val).pair()
            assert Q(out[j,i,0])<=val<=Q(out[j,i,1])
    return out


def core(gpu=False):
    body=Path('r3_tma.cpp').read_text()+'\n'+Path('r3_couplet.cpp').read_text()
    if not gpu:
        return text().split('namespace couplet {')[0]+'''
DX I loadI(const double*x){return I(x[0],x[1]);}
DX double absmax(I t){return t.mag();}
DX double outmul(double u,double v){return hi(u*v);}
DX double outsum(double u,double v){return hi(u+v);}
'''+body
    return Path('r3_box.cu').read_text().split('struct Camera{')[0]+'''
DX bool pos(I t){return t.a>0.&&t.valid();}
DX double absmax(I t){return fmax(fabs(t.a),fabs(t.b));}
DX double outmul(double u,double v){double z=__dmul_ru(u,v);return isfinite(z)?z:INFINITY;}
DX double outsum(double u,double v){double z=__dadd_ru(u,v);return isfinite(z)?z:INFINITY;}
'''+body


def hostsrc():
    return core()+'''
void emit(double*&p,const AM&a){
   *(p++)=a.c.a;*(p++)=a.c.b;
   for(int j=0;j<8;j++){*(p++)=a.g[j].a;*(p++)=a.g[j].b;}
   *(p++)=a.err;
}
}
extern "C" int apply(const double*x,const double*g,const double*nodes,const double*ang,int N,int join,double*out){
    try{
        ApertureModel A;if(!A.open(x,g))return 0;
        for(int j=0;j<3;j++)for(int k=0;k<3;k++)for(int r=0;r<N;r++){
            const double*p=nodes+3*r;
            couplet::Path<AM> path;
            couplet::V<AM> img;
            AM si(loadI(ang+4*j)),co(loadI(ang+4*j+2));
            bool ok=path.trace({A.gm[k],A.gm[1]},{A.gm[3+k],A.gm[4]},A.c,A.t,A.f,A.delta,
              {AM(I(6.25)*I(p[0])),AM(I(6.25)*I(p[1]))},si,co,join,img);
            if(!ok)return 0;
            emit(out,img.x);emit(out,img.y);
        }
        return 1;
    }catch(Invalid&){return 0;}
}
'''


@lru_cache(None)
def lib():
    with tempfile.TemporaryDirectory()as td:
        p=Path(td)/'model.so'
        subprocess.run(['g++','-O3','-fno-fast-math','-ffp-contract=off','-fPIC','-std=c++17','-shared',
               '-x','c++','-','-o',str(p)],input=hostsrc().encode(),check=True)
        m=ct.CDLL(str(p))
        m.apply.argtypes=[ct.c_void_p]*4+[ct.c_int,ct.c_int,ct.c_void_p]
        m.apply.restype=ct.c_int
    return m


def affine(x,g,nodes,ang,join=1):
    raw=np.empty((3,3,len(nodes),2,19))
    args=(x,g,nodes,ang)
    assert all(a.flags.c_contiguous and a.dtype==np.float64 for a in args)
    assert lib().apply(*[a.ctypes.data for a in args],len(nodes),join,raw.ctypes.data)
    assert np.isfinite(raw).all() and np.all(raw[...,-1]>=0.)and np.all(raw[...,0:-1:2]<=raw[...,1:-1:2])
    return raw


def diagnostic(y,nodes):
    W=nodes[None,None,:,2,None]
    c=.5*(y[...,0:-1:2]+y[...,1:-1:2])
    a=c[...,0];b=c[...,1:];e=y[...,-1]
    d=a-(a*W).sum((1,2),keepdims=True)/(3*nodes[:,2].sum())
    cost=(W*d*d).sum()
    derivative=2*((W*d)[...,None]*b).sum((0,1,2,3))
    err=2*(W*abs(d)*e).sum()
    q=np.array([cost,np.abs(derivative).sum(),err,cost-np.abs(derivative).sum()-err])*2500./9.
    return dict(value=q[0],gradient=q[1],remainder=q[2],lower=q[3],max_defect=e.max(),max_linear=np.abs(b).sum(-1).max())


def run(tag='r3tmacheck',size=5):
    iv.REAL=np.float64
    t=time.monotonic()
    lib()
    print('compiled',round(time.monotonic()-t,3))
    nodes,_,a=pupil()
    if size!=16:
        m=small(size,size)
        nodes=np.vstack((m,m*[-1.,1.,1.]))
        nodes[:,2]*=.5
    P=catalog();tests=[]
    q=read('runs/r3phyE_rank.json')['dense_feasible']
    for r in (0,1,2,3,10,11):
        i=q[r]['index']
        for s in ('1/16','1/4','1'):
            x=coordinates('r3oct4t',s)
            st=[]
            for join in (0,1):
                raw=affine(x,G[P[i]],nodes,a,join)
                st.append(diagnostic(raw,nodes))
            tests.append(dict(id=i,scale=s,methods=st))
            print(i,s,[np.round([h[k]for k in ('value','gradient','remainder','lower')],8).tolist()for h in st])
    print('elapsed',time.monotonic()-t)
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(rows=tests,grid=size,seconds=time.monotonic()-t),indent=2)+'\n')


if __name__=='__main__':run(*sys.argv[1:2],*map(int,sys.argv[2:3]))

