"""Nonparaxial achromat continuation with matched dispersion. Create new
kernels from the local trace, leaving prior code and the evaluator intact."""
from d4_native import *
import d4_native as ref,d4_opt as solver,inspect,sys,json,time

def scaled(source):
    i=source.index('    for(int f=0;f<3;f++){',source.index('int trace('))
    j=source.index('        for(int j=0;j<n;j++){\n            const double s=',i)
    y=source[:i]+Path('d5_scale.h').read_text()+source[j:]
    y=y.replace('const double df=fixed?.1*z[6]:-ab/bb;','const double df=-ab/bb;')
    y=y.replace('d[3]=ref+df;', 'd[3]=ref+E*df;')
    y=y.replace('double a=(cc[i]+dd[i]*df)/(l.F*tan[i])-1.;', '''double s=sin(.02617993877991494365*(i+1));
        double a=(cc[i]+dd[i]*df)/(l.F*tan[i])-s*s/(1.+sqrt(1.-E*s*s));''')
    assert 'd[3]=ref+E*df;'in y and 'tan[i])-s*s/'in y and 'beta=z[6];'in y
    return y

@lru_cache(None)
def kernel():
    src=scaled(Path('d4_native.cpp').read_text())
    fp=hashlib.sha256(src.encode()).hexdigest()[:14]
    dst=Path('runs/d5_scale_'+fp+'.so')
    if not dst.exists():
        target=dst.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++','-std=c++17','-fno-fast-math','-ffp-contract=off','-O3','-march=native','-fPIC','-shared','-x','c++','-','-o',str(target)],input=src.encode(),check=True)
        target.replace(dst)
    lib=ct.CDLL(str(dst))
    p,j,d=ct.c_void_p,ct.c_int,ct.c_double
    lib.d4_trace.argtypes=[p,p,p,j,j,d,d,p,p,j]
    return lib
def use_with(base,local):
    from types import FunctionType
    return FunctionType(base.__code__,{**base.__globals__,**local},base.__name__,base.__defaults__)
model=use_with(ref.trace,dict(kernel=kernel))
batch=use_with(solver.batch,dict(kernel=kernel))
def evaluate(x,i,s,E=1.,beta=1.,n=6,m=12):
    z=x.copy();z[6]=beta;z[7]=E*.5
    return model(z,i,s,n,m)
@lru_cache(None)
def gpu():
    import d4_gpu as g
    import cupy as cp
    src=scaled(g.source())
    mod=cp.RawModule(code=src,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    launcher=use_with(g.launch,dict(module=lambda:mod))
    return use_with(g.solve,dict(launch=launcher))

def probe(tag='d5_scale',base='d5_bestApex'):
    x,i,s=load(base);t0=time.monotonic()
    a,g,b=ref.trace(x,i,s,16,32)
    r,v,f=evaluate(x,i,s,1.,1.,16,32)
    print('official grid',r@r,a@a,'norm discrepancy',np.linalg.norm(r-a),np.max(abs(g-v)),flush=True)
    assert np.linalg.norm(a-r)<1.e-10 and np.max(abs(g-v))<1.e-10
    rows=[];blend=[]
    for E in (0.,1.e-12,1.e-8,1.e-4,.01,.1,.25,.5,.75,1.,1.25,1.5,2.):
        try:
            y,h,q=evaluate(x,i,s,E,1.,12,24)
            k,_,_=evaluate(x,i,s,E,0.,12,24)
            z,_,_=evaluate(x,i,s,E,2.,12,24)
        except ArithmeticError:continue
        e=np.linalg.norm(z+k-2*y)
        print('scale',E,y@y,k@k,e)
        if E==0.:assert e<1.e-12
        rows.append([E,y@y,k@k,z@z,e,h.min(),q[21]])
    assert len(rows)>9
    raw=dict(base=base,compare=[r@r,a@a,np.linalg.norm(r-a),np.max(abs(g-v))],
             columns=['epsilon','objective','achromatic','double dispersion','nonlinear spectral defect norm','slack','defocus'],
             trajectory=rows,elapsed=time.monotonic()-t0)
    Path('runs/'+tag+'.json').write_text(json.dumps(raw,indent=1)+'\n')
if __name__=='__main__':probe(*sys.argv[1:])

