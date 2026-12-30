"""Test true ray ranking and a matched short geometry preview for glass pairs.
All optical arithmetic, efficiency statistics and per-pair selection on CUDA.
"""
from pathlib import Path
import argparse,json
from d6gpu import cp,pulse,launch,run,host,alloc,ints,transfer,ident
import d6gpu as d
import d6gpu_atlas as atlas
from d6jet import Switch,start,pool,approx
from d6rank import real
import d6move
PICK=r'''
extern "C" __global__ void dsRank(const double *v,const int *id,int N,int L,int distinct,
                                         int *sel,int *fail){
    int t=threadIdx.x,b=blockIdx.x,c=b/2;
    __shared__ int ixs[128],seen[96];
    __shared__ double key[128];
    for(int k=0;k<L;k++){
        double f=1.e68;
        int u=N;
        for(int i=t;i<N;i+=128){
            double cost=v[b*N+i];
            if(!(cost<f))continue;
            bool pass=true;
            for(int l=0;l<k;l++){
                int j=seen[l];
                if(i==j || (distinct && id[2*i]==id[2*j] && id[2*i+1]==id[2*j+1])){
                    pass=false;break;
                }
            }
            if(pass){u=i;f=cost;}
        }
        key[t]=f;ixs[t]=u;
        __syncthreads();
        for(int j=64;j;j>>=1){
            if(t<j&&(key[t+j]<key[t] || (key[t+j]==key[t]&&ixs[t+j]<ixs[t]))){
                key[t]=key[t+j];ixs[t]=ixs[t+j];
            }
            __syncthreads();
        }
        if(ixs[0]>=N){if(!t)atomicAdd(fail,1);return;}
        if(!t){seen[k]=ixs[0];sel[b*L+k]=c*N+ixs[0];}
        __syncthreads();
    }
}
'''
def preview(a,N,Z,G,S):
    rows=[];keys=[];cnt=[]
    for k in range(0,N,a.block):
        def take(u):return u.reshape(4,N,*u.shape[1:])[:,k:k+a.block].copy().reshape(-1,*u.shape[1:])
        X=take(Z);g=take(G);s=take(S)
        n=len(X)//4
        launch('reset6',(1,),64,n)
        A,cost,ok=d.optimize(X,g,s,3,4,a.look,a.price,a.damping,reps=9)
        work=alloc((8,5));launch('read6',(1,),64,work)
        cnt.append(work[:4])
        cost=cp.where((ok>0)&cp.isfinite(cost)&(cost<1.e19),cost,1.e80)
        rows.append(X.reshape((4,n,9)))
        keys.append(cost.reshape(4,n))
        pulse()
    return cp.concatenate(rows,axis=1).reshape(-1,9),cp.concatenate(keys,axis=1),host(cp.sum(cp.stack(cnt),axis=0))
def choose(N,L,z,f,idx,block):
    key=cp.stack([z,f],axis=1).reshape(8,N)
    wins=alloc((8,L));fail=cp.zeros(1,cp.int32)
    cp.RawKernel(PICK,'dsRank',options=d.FLAGS)((8,),(128,),(key,idx,cp.int32(N),cp.int32(L),cp.int32(block),wins,fail))
    pulse()
    if fail.item():raise ValueError('insufficient distinct pairs')
    p=idx[wins%N]
    same=cp.all(p[::2,:,None,:]==p[1::2,None,:,:],axis=3)
    within=cp.all(p[:,:,None,:]==p[:,None,:,:],axis=3)
    repeat=cp.any(within&(cp.arange(L)[:,None]>cp.arange(L)[None,:]),axis=2)
    report=dict(repeated=host(cp.sum(repeat,axis=1)),common=host(cp.sum(cp.any(same,axis=1),axis=1)),
       chosen=host(wins%N),before=host(z.ravel()[wins]),after=host(f.ravel()[wins]))
    if block and cp.any(repeat).item():raise ValueError('pair uniqueness')
    return wins.ravel(),report
def main(a):
    if not a.name.startswith('d6gpu_') or '/' in a.name:raise ValueError(a.name)
    dst=Path('runs')/(a.name+'.json');tmp=dst.with_suffix('.partial')
    if dst.exists() or tmp.exists():raise FileExistsError(dst)
    d.module=Switch
    names,cat,ban,x,g,ab,S,physical,ref=d.inputs()
    print('begin',a,ident(),flush=True)
    doc=dict(device=ident(),params=vars(a),start=atlas.CLOCK(),official=False,
        anchors=d.ANCHORS,groups=['real_before','real_after'],meters=atlas.METERS,
        control=d.archive_replay(g,S,ref),stages=[])
    def save():tmp.write_text(json.dumps(doc,allow_nan=False)+'\n')
    seeds,gs,idx=pool(a.pool,names,cat)
    Z,G,Q=start(a.charts,seeds,gs);N=len(seeds);L=a.pairs
    doc.update(pilot_rows=N,catalog_names=names)
    p,c0=real(Z,G,Q,N,3,4,a.price);z=p[:,:,0].copy()
    print('initial',c0,flush=True)
    X,c1,c2=preview(a,N,Z,G,Q)
    # Both orders use the same previewed geometry for candidates that
    # survived in both pools. No warm start advantage in the comparison.
    valid=(z<1.e19)&(c1<1.e19)&cp.all(cp.isfinite(X),axis=1).reshape(4,N)
    if a.exclude:
        reference=ints([[names.index(v) for v in d.read('models/'+r+'.json')['ids']] for r in a.exclude])
        reject=cp.any(cp.all(idx[:,None,:]==reference[None,:,:],axis=2),axis=1)
        valid&=~reject[None,:]
    win,doc['selection']=choose(N,L,cp.where(valid,z,1.e80),cp.where(valid,c1,1.e80),idx,not a.repeat)
    X=X[win].copy();U=G[win].copy();I=idx[win%N].copy();sl=Q[win].copy()
    doc.update(initial_counts=c0,preview_counts=c2,valid=host(cp.sum(valid,axis=1)),
         seed_states=host(X),index=host(I),slots=host(sl),picked=atlas.CLOCK())
    save()
    print('selected',doc['valid'],doc['selection']['common'],doc['selection']['repeated'],flush=True)
    for p in [(3,4,a.warm,1.,.023),(5,6,a.fine,7.,.009),(7,9,a.final,75.,.003)]:
        t=atlas.CLOCK()
        launch('reset6',(1,),64,L)
        A,val,status=d.optimize(X,U,sl,*p,reps=9)
        z1,g1,who,slots,state,rec=atlas.finish(L,X,U,I,sl,A,val,status)
        rec.update(start=t,end=atlas.CLOCK(),conf=p)
        doc['stages'].append(rec);save()
        print('after',p,[j['best_screen_feasible_or_sentinel'] for j in rec['stats']],flush=True)
    doc['final']=d.replay(names,z1,g1,who,slots,state,(doc,g,ref))
    doc.update(end=atlas.CLOCK());save();tmp.replace(dst)
    print('wrote',dst,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--charts',nargs=4,type=int,default=[10,0,1,3],choices=d6move.CHARTS)
    p.add_argument('--pool',nargs='+',default=['d6gpu_secant1','d6gpu_conj1','d6gpu_simp1','d6gpu_simp3'])
    p.add_argument('--exclude',nargs='*',default=['d5_bestApex','d5_bphUpper'])
    p.add_argument('--price',type=float,default=.8)
    p.add_argument('--damping',type=float,default=.023)
    p.add_argument('--repeat',action='store_true')
    for k,v in [('warm',38),('look',2),('fine',28),('final',25),('block',192),('pairs',24)]:
        p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    if not 3<=a.pairs<=96 or not 1<=a.block<=384 or a.look<1:raise ValueError('budget')
    main(a)

