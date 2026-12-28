"""Re-evaluate leading alternatives using second-order CPU intervals.
Replace the input conversion only. The R2 jet arithmetic is unchanged.
"""
from r3_glass import *
import ctypes as ct
import subprocess,tempfile


def build(target):
    src=Path('r2_enclose.cpp').read_text()
    start=src.index('        for(int j=0;j<3;j++){',src.index('void init('))
    end=src.index('\n    }\n    XY ray',start)
    init="""
        for(int j=0;j<3;j++){
            I m=ng[1][j+1],dn=m-ng[1][j];
            c[j]=variable(I(spec[2*j],spec[2*j+1]),j,frame);
            d[j]=variable(I(spec[6+2*j],spec[7+2*j]),j+3,frame);
            v=v-dn*a*c[j];
            a=a+v*d[j]*inv(m);
        }
        I dn=ng[1][4]-ng[1][3];
        f0=I(spec[14],spec[15]);
        J f=variable(f0,7,frame);
        c[3]=(v+inv(f))/(a*dn);
        d[3]=a*f+variable(I(spec[12],spec[13]),6,frame);"""
    src=src[:start]+init+src[end:]
    subprocess.run(['g++','-x','c++','-std=c++17','-fPIC','-O3','-shared',
                    '-fno-fast-math','-ffp-contract=off','-o',str(target),'-'],input=src.encode(),check=True)


def test(lib,pair,factor):
    box=read('runs/r2_certexact.json')
    n,_,ang=pupil()
    glass=G[pair]
    w=[Q(box['radius'])*Q(factor)]*7+[Q(box['delta_efl_mm'])*Q(factor)]
    radius=np.array([iv.bracket(x).h for x in w])
    args=(inputs(0.),glass,np.array(box['frame']),radius,ang,n)
    for x in args:assert x.dtype==np.float64 and x.flags.c_contiguous
    out=np.empty((83,2))
    got=lib.certify(*[x.ctypes.data for x in args],len(n),out.ctypes.data)
    assert got==out.size
    g=iv.Interval(out[3:11,0],out[3:11,1])
    H=iv.Interval(out[19:,0].reshape(8,8),out[19:,1].reshape(8,8))
    disp=iv.Interval(-radius,radius)
    t1=(disp*g).total()
    t2=(disp[:,None]*H*disp[None,:]).total()*.5
    e=iv.Interval(*out[1])
    return dict(material=[names[k]for k in pair],center=e.pair(),linear=t1.pair(),second=t2.pair(),
                lower=float((e+t1+t2).l),natural=out[2].tolist(),anchor_gradient=out[3:11].tolist())


def check(tag,limit=5):
    with np.load('runs/'+tag+'_tilted.npz')as data:
        P,C,L,G0=[data[k] for k in ('i','center','low','gradient')]
    info=read('runs/'+tag+'_tilted.json')
    ref=G[load('r2edge')[1]]
    candidates=np.argsort(L)[:limit]
    out=[]
    with tempfile.TemporaryDirectory()as tmp:
        so=Path(tmp)/'cross.so'
        build(so)
        lib=ct.CDLL(str(so))
        lib.certify.argtypes=[ct.c_void_p]*6+[ct.c_int,ct.c_void_p]
        lib.certify.restype=ct.c_int
        for j in candidates:
            row=test(lib,P[j],info['factor'])
            gc=np.array(row['anchor_gradient'])
            assert np.all((gc[:,1]>=G0[0,j])&(gc[:,0]<=G0[1,j]))
            assert row['center'][0]<=C[1,j] and row['center'][1]>=C[0,j]
            row.update(gpu_lower=L[j],gpu_center=C[:,j].tolist(),reference=bool(np.array_equal(G[P[j]],ref)))
            print(row['material'],row['lower'],L[j])
            if not row['reference']:assert row['lower']>info['threshold']
            out.append(row)
    Path('runs/'+tag+'_cpu.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':check(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 5)

