"""Exact pupil moment penalty continuation. All optical arithmetic on CUDA.
Do not run directly. Use o6submit.sh. No optimizer or merit fallback.
"""
from pathlib import Path
from functools import lru_cache
import argparse,json
from d6gpu import cp,pulse,launch,run,host,alloc,ints,transfer,ident
import d6gpu as d
import d6move,d6jet
import d6gpu_atlas as atlas
from d6split import Split,section,EXTRA_FLAGS

FIELDS=('raw','common_sine2','common_departure','astig_FC','astig_secondary','rest',
        'weighted','expected','closure','xx','yy','sine2_fit','outer','FC_peak','sec_peak','common')
HEADER=r'''
__device__ O6PW d6amp;
__device__ int d6active;
extern "C" __global__ void d6set(double ac,double ad,double af,double as,int en){
    d6amp=O6PW{ac,ad,af,as};d6active=en;
}
'''
WEIGHT=r'''
    if(d6active){
        O6PW scale=route?d6amp:O6PW{1.,1.,1.,1.};
        if(!o6Project<3>(out,P,n,scale,nullptr)||!o6Project<3>(work,P,n,scale,nullptr))return -6;
        ab=bb=0.;
        for(int t=0;t<m;t++){ab+=out[t]*work[t];bb+=work[t]*work[t];}
    }
'''
DIAGNOSTIC=r'''
extern "C" __global__ void d6Inspect(int bmax,const double*Z,const double*G,const int*S,const double*P,int n,
             double*Y,double*info,double*work,const double*reference,double*report,int*fail){
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=bmax)return;
    int started=0;
    double*o=Y+b*(18*n+NC);
    int ok=trace(Z+9*b,G+6*b,P,n,S[b],2.e-8,.47,o,info+32*b,work+b*18*n,true,&started,0);
    double*t=report+16*b;
    if(ok<=0||!o6Project<3>(o,P,n,d6amp,t)||!isfinite(t[0])||
       !(fabs(t[0]-reference[b])<1.e-10))atomicAdd(fail,1);
}
'''
@lru_cache(None)
def optics():
    src=atlas.metered_source()
    src=src[:src.index('constexpr int NZ=')]+section(src,'// One bundle per thread.','// r^T r,')
    for before,after in [('bool fixed,int *started)','bool fixed,int *started,int route)'),
                         ('false,&started);','false,&started,(b/group6)&1);'),
                         ('if(!(bb>1.e-16))return -5;',WEIGHT+'if(!(bb>1.e-16))return -5;')]:
        if src.count(before)!=1:raise RuntimeError('Trace mismatch '+before)
        src=src.replace(before,after)
    return cp.RawModule(code=Path('../o6project.cuh').read_text()+HEADER+src+DIAGNOSTIC,options=EXTRA_FLAGS)

class Routes:
    @staticmethod
    def get_function(key):
        if key in ('eval4','read6','reset6','d6set','d6Inspect'):
            return optics().get_function(key)
        if key in ('initmove6','bundles6','audit6'):return d6move.module().get_function(key)
        return Split.get_function(key)

def normtest(Z,G,S,ref,amp,nr,na):
    P=d.quadrature(nr,na,rim=0,full=1)
    b,n=len(Z),len(P)
    y=cp.empty((b,18*n+25));info=cp.zeros((b,32));work=cp.empty((b,18*n))
    report=cp.zeros((b,16));fail=cp.zeros(1,cp.int32)
    launch('d6set',(1,),1,*amp,0)
    run('d6Inspect',b,32,b,Z,G,S,P,n,y,info,work,ref,report,fail)
    pulse(force=True)
    if fail.item():raise ValueError(('Norm test',host(report),host(ref)))
    return dict(zip(d.ANCHORS,[dict(zip(FIELDS,r)) for r in host(report)]))

def seed(a,labels,cat):
    if a.seeds:
        history=d.read('runs/'+a.seeds+'.json')
        if labels!=history['catalog_names']:raise ValueError('Glass list')
        X=transfer(history['seed_states']);I=ints(history['index']);S=ints(history['slots'])
        G=cat[I].reshape(-1,6)
        if len(X)%8:raise ValueError('seed file has 8 paired cohorts')
        L=len(X)//8
        for q in [X,G,I,S]:
            z=q.reshape((8,L,*q.shape[1:]))
            if cp.any(z[1::2]!=z[::2]).item():raise ValueError('Not paired')
        return L,X,G,I,S,history['params']['charts']
    items=[d.read('models/'+k+'.json') for k in d6move.SEEDS]
    L=len(items)
    indx=ints([[labels.index(v) for v in p['ids']] for p in items])
    z=transfer([p['z'] for p in items]);g=cat[indx].reshape(-1,6)
    X,G,S=d6jet.start(a.charts,z,g)
    def dup(y):
        sh=y.shape[1:]
        return cp.repeat(y.reshape((4,L,*sh)),2,axis=0).reshape((8*L,*sh)).copy()
    return L,dup(X),dup(G),cp.tile(indx,(8,1)),dup(S),a.charts


def main(a):
    if not a.name.startswith('d6gpu_') or '/' in a.name:raise ValueError('tag')
    dst=Path('runs')/(a.name+'.json');tmp=dst.with_suffix('.partial')
    if tmp.exists() or dst.exists():raise FileExistsError(dst)
    d.module=Routes
    doc=dict(device=ident(),start=atlas.CLOCK(),settings=vars(a),options=EXTRA_FLAGS,
         official=False,stages=[],groups=['plain','mode_continuation'])
    labels,cat,blocked,z,g,ids,s,state,ref=d.inputs()
    doc['baseline']=d.archive_replay(g,s,ref)
    def save():
        tmp.write_text(json.dumps(doc,allow_nan=False)+'\n')
    print('Starting D projector',doc['device'],a,flush=True)
    for nr,na in [(16,64),(32,128)]:
        key=f'modes{nr}'
        doc[key]=normtest(z,g,s,ref,a.weight,nr,na)
        print(key,doc[key],flush=True)
        save()
    if a.control:tmp.replace(dst);return
    L,X,G,I,S,charts=seed(a,labels,cat)
    doc.update(L=L,charts=charts,catalog_names=labels,seed_states=host(X),index=host(I),slots=host(S))
    save()
    plan=[(3,4,a.warm,1.,.023),(3,4,a.steps,1.,.023),(5,6,a.fine,7.,.009),(7,9,a.final,75.,.003)]
    for k,conf in enumerate(plan):
        t=atlas.CLOCK()
        launch('reset6',(1,),64,L)
        launch('d6set',(1,),1,*a.weight,1 if k==0 else 0)
        A,val,status=d.optimize(X,G,S,*conf,reps=9)
        z1,g1,who,slots,state,rec=atlas.finish(L,X,G,I,S,A,val,status)
        rec.update(start=t,end=atlas.CLOCK(),conf=conf,weighted_experimental_arm=(k==0))
        # Count only valid paired observations. Invalids never enter the comparison.
        prices=A[:,26].reshape((4,2,L))
        ok=((A[:,27]>=0)&(status>0)).reshape((4,2,L))
        comparable=cp.all(ok,axis=1)
        difference=prices[:,1,:]-prices[:,0,:]
        if k:
            rec.update(paired_screen=host(cp.stack([cp.sum(comparable,axis=1),
                cp.sum(comparable&(difference<-1.e-12),axis=1),cp.sum(comparable&(difference>1.e-12),axis=1),
                cp.sum(cp.where(comparable,difference,0.),axis=1)],axis=1)),
                paired_columns='feasible_both, wins, losses, sum weighted-minus-plain after restoring native merit')
        doc['stages'].append(rec)
        print('stage',k,[t['best_screen_feasible_or_sentinel'] for t in rec['stats']],flush=True)
        save()
    doc['final']=d.replay(labels,z1,g1,who,slots,state,(doc,g,ref))
    doc.update(end=atlas.CLOCK())
    save();tmp.replace(dst)
    print('saved',dst,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--control',action='store_true')
    p.add_argument('--charts',nargs=4,type=int,choices=d6move.CHARTS,default=[10,0,1,3])
    p.add_argument('--seeds',help='d6gpu_jet1 or similar paired starting states.')
    p.add_argument('--warm',type=int,default=24)
    p.add_argument('--steps',type=int,default=18)
    p.add_argument('--fine',type=int,default=28)
    p.add_argument('--final',type=int,default=25)
    p.add_argument('--weight',type=float,nargs=4,default=[.32,1.8,2.3,1.25])
    main(p.parse_args())
