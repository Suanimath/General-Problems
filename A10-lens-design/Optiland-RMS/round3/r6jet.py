"""Two-sided mixed residuals after the half-system corrections.
Run through gpuq. All branch selection, validation and error statistics on CUDA.
"""
import argparse
from pathlib import Path
from o6host import cp,pulse
from r6height import FLAGS
from r6gpu_search import empty,launch,kernel,down
from r6finite import run
METHODS=('additive','cubic','fifth','full')
def quantile(E):
    # Non-negative squared errors. Selecting two order statistics by bits
    # avoids loading an entire GPU sorting backend for this one diagnostic.
    if E.shape[1]!=4 or not cp.all(cp.isfinite(E)&(E>=0.)).item():
        raise ValueError('invalid error squares')
    out=cp.empty((2,4))
    rank=cp.RawKernel(r'''
    extern "C" __global__ void select8(const double *E,int n,double *ans) {
        int j=blockIdx.x,t=threadIdx.x,k=n/(j<4?4:2);
        __shared__ int cnt[128];
        unsigned long long root=0;
        for(int b=62;b>=0;--b){
            unsigned long long pivot=root|(1ULL<<b);
            int m=0;
            for(int i=t;i<n;i+=128)
                m+=((unsigned long long)__double_as_longlong(fabs(E[4*i+(j%4)]))<pivot);
            cnt[t]=m;
            __syncthreads();
            for(int s=64;s>0;s>>=1){
                if(t<s)cnt[t]+=cnt[t+s];
                __syncthreads();
            }
            if(cnt[0]<=k)root=pivot;
            __syncthreads();
        }
        if(!t)ans[j]=__longlong_as_double(root);
    }
    ''','select8',options=FLAGS)
    rank((8,),(128,),(cp.ascontiguousarray(E),cp.int32(len(E)),out))
    pulse()
    for i,k in enumerate((len(E)//4,len(E)//2)):
        if not cp.all((cp.sum(E<out[i],axis=0)<=k)&(cp.sum(E<=out[i],axis=0)>k)).item():
            raise ArithmeticError('order statistic')
    return out
def compare(a,mod,m,layer,base,g,near,W,A,inv,table,shifts,stats):
    n=a.width**3
    if layer.N!=36:raise RuntimeError('unexpected number of residual components')
    total=len(table)
    aux=cp.RawModule(code=Path('../../o6jet5.cuh').read_text()+'\n'+Path('r6jet.cu').read_text(),
                   options=FLAGS+('--Ofast-compile=mid',))
    half=empty(4*n,64)
    launch(m,'rfload',4*n,(base,g,near,a.width,a.skip,n,0,4*n,half))
    launch(aux,'rjhalf',4*n,(half,shifts,stats,4*n))
    def render(z):
        count=len(z)
        real,con,bad,score=layer.evaluate(z)
        rows=empty(3,count,1080)
        rows[0]=real[:,0]
        p=empty(count,47)
        launch(mod,'geometry',count,(z,count,1,5,p,bad))
        X=empty(2,count,1092)
        maps=empty(count*3,20)
        launch(aux,'rjmap',count*3,(p,count,maps,bad),32)
        launch(aux,'rjplane',count*540,(maps,layer.p,count,36,X[0],X[1]))
        for k in (0,1):kernel(mod,'residual',count*5,(X[k],layer.p,1,36,bad,rows[k+1]))
        pulse()
        return rows,bad,con
    ref,b0,_=render(base)
    checks=cp.sum((ref-ref[0:1])**2,axis=2)
    if b0.item() or not cp.all(cp.abs(ref[0]-W[0,0])<1.e-11).item():raise RuntimeError('real anchor')
    print('reference energy errors',down(checks),flush=True)
    b=a.batch
    left=empty(3,4*n,1080)
    fails=cp.zeros(4*n,cp.int32)
    for off in range(0,4*n,b):
        p=half[off:off+b]
        left[:,off:off+b],fails[off:off+b],_=render(p)
        if off%(b*8)==0:pulse()
    pulse(force=True)
    pool=empty(total,64);cost=cp.zeros((total,4,12));delta=empty(total,4,23)
    for off in range(0,total,b):
        z=pool[off:off+b]
        u=len(z)
        idx=cp.empty((u,2),cp.int32)
        launch(aux,'rjwhole',u,(base,half,table,n,a.strata,off,u,z,idx))
        y,bad,c=render(z)
        aux.get_function('rjmodel')((u,4),(128,),(ref,W,A,inv,left,y,fails,bad,c,idx,4*n,u,off,
                                                a.eta,a.penalty,a.trust,stats,cost,delta))
        pulse()
    use=cp.all(cost[:,:,1]>0.,axis=1)
    if not cp.any(use).item():raise ValueError('no matched starts')
    matched=cost[use]
    errors=matched[:,:,3]
    stats2=quantile(errors)
    summary=dict(matched=len(matched),total=total,check=down(checks),failed_halves=down(cp.sum(fails)),
       cross_error_mean=down(cp.mean(errors,axis=0)),error_less_than_additive=down(cp.sum(errors<errors[:,0:1],axis=0)),
       at_lower_quartile=down(stats2[0]),at_median=down(stats2[1]),
       lowest_prediction=down(cp.min(matched[:,:,0],axis=0)))
    print('test mixed residuals',summary,flush=True)
    pick=[METHODS.index(x) for x in a.types]
    z=empty(a.pairs*2,64);rows=empty(a.pairs*2,54)
    bad=cp.zeros(1,cp.int32)
    aux.get_function('rjchoose')((a.pairs,2),(128,),(pool,cost,delta,table,n,a.strata,a.pairs,a.seed,
                      *pick,a.limit,z,rows,bad))
    pulse(force=True)
    if bad.item():raise ValueError('empty stratum')
    print('picks',down(rows[:2,:6]),flush=True)
    return z,dict(arms=a.types,methods=METHODS,diagnostics=summary,
          fields='shape front back changes method fraction, then four blocks: rank valid residual2 mixed_error2 predicted2 realized_at_linear_step2 min_slack penalty2 norm2 maxstep contact prior2',
          screen=down(rows))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name,i in [('width',12),('skip',0),('pairs',24),('strata',4),('changes',3),('seed',367),
                   ('steps',26),('keep',5),('audit',2),('polish',48),('batch',192)]:
        p.add_argument('--'+name,type=int,default=i)
    p.add_argument('--eta',type=float,default=.0003)
    p.add_argument('--penalty',type=float,default=60.)
    p.add_argument('--trust',type=float,default=.0003)
    p.add_argument('--limit',type=float,default=.75)
    p.add_argument('--types',choices=METHODS,nargs=2,default=['additive','fifth'])
    p.add_argument('--out',required=True)
    p.add_argument('--scan',action='store_true')
    a=p.parse_args()
    if not (2<=a.width<=16 and a.skip>=0 and a.width+a.skip<=64 and a.strata in (1,2,4,8)
           and a.pairs%(2*a.strata)==0 and 0<a.audit<=a.keep<=a.pairs):raise ValueError(a)
    run(a,compare)
