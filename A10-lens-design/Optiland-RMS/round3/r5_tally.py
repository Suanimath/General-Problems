"""Count launches, early ray failures, mechanical replays, Newton paths and pullbacks.
The original CLI and q4_adj.so are untouched, only a proposal kernel is metered.
"""
import ctypes as ct,sys,time,subprocess,hashlib
import numpy as np
from pathlib import Path
import q4_cpu as c
import q4_core as qc
from functools import lru_cache
fields='calls derivative_calls paraxial_prepare rejected_before_trace bundle_launches aperture_launches aim_iterations surface_attempts aim_retries completed aperture_replays adjoint_calls unresolved_aim'.split()
def code():
    src=Path('adjoint.cu').read_text()
    p=src[src.index('extern "C" __global__ void prepare'):src.index('extern "C" __global__ void chain')]
    p=p.replace('extern "C" __global__ void prepare(','static inline void prepare(int j,double step,')
    p=p.replace('int j=blockIdx.x*blockDim.x+threadIdx.x;','').replace('double','long double').replace('2e-7','step')
    r=src[src.index('struct V'):src.index('extern "C" __global__ void prepare')]+src[src.index('D double relative'):src.index('// Shift and weight')]
    r=r.replace('extern "C" __global__ void rays(','static inline void rays(int j,')
    r=r.replace('int j=blockIdx.x*blockDim.x+threadIdx.x;','')
    meta="""
static long long tally[13]={};
static thread_local double lens_slope[15*8192*2];
extern "C" void r5_counts(long long *out,int reset) {
   std::copy_n(tally,13,out);
   if(reset)std::fill_n(tally,13,0LL);
}
extern "C" void r5_slope(double *out,int count){std::copy_n(lens_slope,count,out);}
"""
    def edit(s,a,b):
        assert s.count(a)==1,(a,s.count(a))
        return s.replace(a,b)
    r=edit(r,' Step steps[12];',' tally[4+radii]++;Step steps[12];')
    r=edit(r,'  Tangent dx=','  tally[6]++;Tangent dx=')
    r=edit(r,'   double c=s[i],d=s[12+i],t=relative','   tally[7]++;double c=s[i],d=s[12+i],t=relative')
    r=edit(r,'retry=true;break;','tally[8]++;retry=true;break;')
    r=edit(r,'if(retry)continue;',"""if(retry)continue;
  tally[9]++;
  if(errx*errx+erry*erry>1e-16)tally[12]++;
  if(!radii){
    double a=(dy.ts.y*errx-dy.ts.x*erry)*inv,b=(dx.ts.x*erry-dx.ts.y*errx)*inv;
    V z=v+dx.v*a+dy.v*b;
    lens_slope[2*rid]=z.x/z.z;lens_slope[2*rid+1]=z.y/z.z;
  }""")
    r=edit(r,'Step H=steps[i];V P=H.P;','tally[10]++;Step H=steps[i];V P=H.P;')
    r=edit(r,'if(R>1)back(steps,inc','if(R>1)tally[11]++;if(R>1)back(steps,inc')
    q=Path('q4_adj.cpp').read_text()
    q=edit(q,'if(mode<6||!prepare0(x,mode,43,S,T,R,cfg))return 0;',
         'tally[0]++;tally[1]+=R>1;tally[2]+=2*R-1;if(mode<6||!prepare0(x,mode,43,S,T,R,cfg)){tally[3]++;return 0;}')
    return q.replace('// PREPARE',meta+p).replace('// RAYS',r)
def build():
    q=code()
    tmp=Path('runs/r5_fee.tmp.so')
    subprocess.run(['g++','-std=c++17','-march=native','-ffp-contract=fast','-O3','-fno-math-errno','-fPIC','-x','c++','-shared','-o',str(tmp),'-'],input=q,text=True,check=True)
    tmp.replace('runs/r5_fee.so')
    Path('runs/r5_fee.sha256').write_text(hashlib.sha256(q.encode()).hexdigest()+'\n')
@lru_cache(None)
def lib():
    assert Path('runs/r5_fee.sha256').read_text().strip()==hashlib.sha256(code().encode()).hexdigest()
    a=ct.CDLL('./runs/r5_fee.so');p=ct.c_void_p;i=ct.c_int
    a.q4raw.argtypes=[p,p,i,p,i,i,i,p,p,p,p,p]
    a.q4final.argtypes=[p,p,i,i,p,p,p,p,p]
    a.r5_counts.argtypes=a.r5_slope.argtypes=[p,i]
    a.r5_counts.restype=a.r5_slope.restype=None
    return a
def cost(reset=False):
    a=np.zeros(len(fields),np.int64)
    lib().r5_counts(a.ctypes.data,int(reset));return dict(zip(fields,a.tolist()))
class Meter(c.CPU):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        assert self.N<=8192 and self.mode>=6
        self.lib=lib()
    def slopes(self):
        a=np.empty((5,3,self.N,2))
        self.lib.r5_slope(a.ctypes.data,a.size);return a
if __name__=='__main__':build()
