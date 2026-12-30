"""Read-only native ray tracer instrumentation. CPU FP64, single thread.
A path starts before aiming and completes after the fourth refraction.
Count individual surface calls, successful/failed trace invocations and
finite-difference Jacobian requests, including all failed proposals.
"""
from functools import lru_cache
import ctypes as c, hashlib, subprocess, os, json
from pathlib import Path
import numpy as np
from d4_native import G, names, load, nodes, NC, trace as plain
FIELDS = ('trace_calls', 'rays_started', 'rays_finished','hit_calls','snell_calls',
          'traces_finished','jacobians_started','jacobians_finished','opt_calls','proposals')
def src():
    source=Path('d4_native.cpp').read_text()
    def edit(a,b):
        nonlocal source
        assert source.count(a)==1, (a,source.count(a))
        source=source.replace(a,b)
    edit('constexpr int NC=25;', '''constexpr int NC=25;
    static unsigned long long meter[10]={};
    extern "C" void d5gc_counter(unsigned long long *out, int clear) {
        std::copy_n(meter,10,out);
        if(clear)std::fill_n(meter,10,0ULL);
    }
    ''')
    edit('inline bool hit(Ray a,double c,Cap& q) {','inline bool hit(Ray a,double c,Cap& q) {++meter[3];')
    edit('Cap& q,Ray& b) {','Cap& q,Ray& b) {++meter[4];')
    edit('Path l;', '++meter[0];Path l;')
    edit('double ox,oy,err;', '++meter[1];double ox,oy,err;')
    edit('double a=q.l/q.n,b=q.m/q.n;', '++meter[2];double a=q.l/q.n,b=q.m/q.n;')
    edit('    return 1;\n}', '    ++meter[5];return 1;\n}')
    edit('int m=w.m,p=6','++meter[8];int m=w.m,p=6')
    edit('if(update){\n            bool bad=false;', 'if(update){++meter[6];\n            bool bad=false;')
    edit('if(bad)break;', 'if(bad)break;++meter[7];')
    edit('double next=call(t,tmp)', '++meter[9];double next=call(t,tmp)')
    source += r'''
namespace d4 {
extern "C" int d5gc_cost(const double*z,const double*G,const double*P,int n,int slot,
                        double eps, double mu, double* out,double*buf,int fixed) {
    int m=18*n;
    int r=trace(z,G,P,n,slot,eps,0.,buf,out,buf+m+NC,fixed!=0);
    if(r>0){
        out[26]=dot(buf,buf,m);out[27]=*std::min_element(buf+m,buf+m+NC);
        out[28]=cost(buf,m,mu);
    }
    return r;
}
}
'''
    return source
@lru_cache(None)
def kernel():
    code=src().encode()
    fp=hashlib.sha256(code).hexdigest()[:14]
    dst=Path('runs/d5gc_native_'+fp+'.so')
    if not dst.exists():
        tmp=dst.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++','-std=c++17','-fno-fast-math','-ffp-contract=off','-O3','-march=native',
              '-fPIC','-shared','-x','c++','-','-o',str(tmp)],input=code,check=True)
        tmp.replace(dst)
    lib=c.CDLL(str(dst));p,j,d=c.c_void_p,c.c_int,c.c_double
    lib.d5gc_counter.argtypes=[p,j];lib.d5gc_counter.restype=None
    lib.d5gc_cost.argtypes=[p,p,p,j,j,d,d,p,p,j];lib.d5gc_cost.restype=j
    lib.d4_batch.argtypes=[p,p,p,p,j,j,j,d,d,d,d,d,j,p,p];lib.d4_batch.restype=None
    return lib
def read(clear=False):
    a=np.zeros(len(FIELDS),np.uint64)
    kernel().d5gc_counter(a.ctypes.data,int(clear))
    return dict(zip(FIELDS,map(int,a)))
@lru_cache(None)
def grid(n,m,full=False):
    p=nodes(n,m,full)
    return len(p),p.ctypes.data,p,np.empty(len(p)*36+NC)
@lru_cache(None)
def glass(a,b):
    g=G[[a,b]].copy('C')
    return g.ctypes.data,g
def call(z,i,s,n,m,eps=0.,mu=0.,full=False,fixed=False):
    count,p,_,buf=grid(n,m,full)
    g,_=glass(*i)
    out=np.zeros(29)
    assert z.shape==(9,) and z.dtype==np.float64 and z.flags.c_contiguous
    ret=kernel().d5gc_cost(z.ctypes.data,g,p,count,s,eps,mu,out.ctypes.data,buf.ctypes.data,int(fixed))
    if ret==1 and not np.isfinite(out).all():ret=-9
    if ret!=1:out[26:29]=[np.inf,-np.inf,1e10]
    return ret,out
def fit(z,i,s,n,m,steps,eps,mu,damp,limit=.20,mode=0):
    count,p,_,_=grid(n,m)
    g,_=glass(*i)
    b=np.zeros(32);val=c.c_double()
    assert z.shape==(9,) and z.dtype==np.float64 and z.flags.c_contiguous
    slot=c.c_int(s)
    kernel().d4_batch(z.ctypes.data,g,c.byref(slot),p,1,count,steps,eps,0.,mu,damp,limit,mode,b.ctypes.data,c.byref(val))
    return val.value,b
def test(tag='d5gc_meter'):
    rng=np.random.default_rng(39083)
    check=read(True)
    trials=0; nfail=0; totals={k:0 for k in FIELDS}
    for key in ('r3fit90172','r3fit90103','d5_bestApex'):
        z,i,s=load(key)
        ret,out=call(z,i,s,16,64,full=True)
        r,g,b=plain(z,i,s,16,64,full=True)
        assert ret==1 and abs(out[26]-r@r)<1.e-15 and out[27]==min(g) and np.array_equal(b,out[:26])
        chk=read(True)
        assert chk['rays_finished']==9*(16*64+4)==chk['rays_started'] and chk['snell_calls']==chk['rays_finished']*4,(key,chk)
        x=z.copy()
        val,b=fit(x,i,s,4,6,12,1.e-6,10.,.001)
        chk=read(True);assert chk['trace_calls']==b[30] and chk['opt_calls']==1
        for j in range(64):
            x=z.copy();x[:6]+=rng.standard_normal(6)*(.018 if j%2 else .7)
            ret,out=call(x,i,s,4,7)
            try:r,g,b=plain(x,i,s,4,7)
            except ArithmeticError as exc:
                assert ret==exc.args[0]
                nfail+=1
            else:
                assert ret==1 and np.array_equal(b,out[:26]) and abs(out[26]-r@r)<1.e-12*max(1.,r@r) and out[27]==min(g)
            trials+=1
        for k,v in read(True).items():totals[k]+=v
    print('tests',trials,nfail)
    assert trials==totals['trace_calls'] and trials-nfail==totals['traces_finished']
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(cases=trials,failures=nfail,counters=totals,
      source=hashlib.sha256(src().encode()).hexdigest()),indent=1)+'\n')
if __name__=='__main__':test()
