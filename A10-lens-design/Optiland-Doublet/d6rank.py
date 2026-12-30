"""CUDA recall and pilot calibration of the two pupil jets. The four
historical references are measured separately and never alter the fitted
pool, stripes or controls. The true-ray comparison uses one common focus.
"""
import argparse,json
from pathlib import Path
import d6gpu as d
from d6gpu import cp,pulse,ints,ident,alloc,host,transfer,run,launch
from d6gpu_atlas import CLOCK,METERS
from d6jet import Switch,approx,start,pool
import d6move
from functools import lru_cache
@lru_cache(None)
def ranker():
    return cp.RawKernel(r'''
extern "C" __global__ void dense_order(const double *a, int N, int *dst) {
    int j=blockDim.x*blockIdx.x+threadIdx.x;
    if(j>=N)return;
    int b=blockIdx.y*N;
    double r=a[b+j];int k=0;
    for(int t=0;t<N;t++) {
        double v=a[b+t];
        k+=int(v<r || (r==v && t<j));
    }
    dst[b+k]=j;
}
''','dense_order',options=d.FLAGS)
def order(a):
    batch,n=a.shape; out=alloc((batch,n))
    if not cp.all(cp.isfinite(a)).item():raise ValueError('nonfinite ranking key')
    ranker()(((n+127)//128,batch),(128,),(cp.ascontiguousarray(a),cp.int32(n),out))
    pulse()
    return out
def real(z,g,q,nu,n,m,weight):
    approx(False)
    rows=[];counts=[]
    for k in range(0,nu,192):
        def part(u):
            return u.reshape(4,nu,*u.shape[1:])[:,k:k+192].copy().reshape(-1,*u.shape[1:])
        X=part(z)
        table,meters=true_part(X,part(g),part(q),len(X)//4,n,m,weight)
        rows.append(table);counts.append(meters)
    return cp.concatenate(rows,axis=1),host(cp.sum(cp.stack(counts),axis=0))
def true_part(z,g,q,nu,n,m,weight):
    p=d.quadrature(n,m);B=len(z);N=len(p);M=18*N+25
    assert B==4*nu
    A=cp.zeros((B,32))
    Y=cp.empty((B,M));W=cp.empty((B,M-25));ok=alloc(B)
    launch('reset6',(1,),64,nu)
    run('eval4',B,64,z,g,q,p,N,B,1,2.e-8,.47,1.e-7,Y,W,A,ok)
    r=cp.empty(B)
    run('final4',B,64,z.copy(),Y,A,r,cp.zeros(B,cp.int32),B,M,weight,0,9)
    counts=alloc((8,5));launch('read6',(1,),64,counts)
    pulse()
    score=A[:,26].copy();slack=A[:,27].copy()
    valid=(ok>0)&cp.isfinite(r)
    return cp.stack((cp.where(valid,r,1.e80),cp.where(valid,score,1.e80),
                     cp.where(valid,slack,-1.e80)),axis=1).reshape(4,nu,3),counts[:4].copy()
def jet(z,g,q,n,weight,order):
    Switch.order=order;approx(True)
    B=len(z);a=cp.zeros((B,5));r=cp.empty(B);meter=cp.zeros((4,4),cp.int32)
    run('j6rate',B,64,B,z,g,q,weight,r,a,meter,n)
    good=r<1.e70
    table=cp.stack((r,cp.where(good,a[:,0],1.e80),cp.where(good,a[:,1],-1.e80)),axis=1)
    pulse()
    return table.reshape((4,n,3)),host(meter)
def rank(a,t,take):
    b=cp.arange(4)[:,None]
    top=order(a)[:,:take]
    k=order(t)[:,:take]
    matches=cp.sum(cp.any(k[:,:,None]==top[:,None,:],axis=2),axis=1)
    pos=cp.sum(a<a[b,k[:,:1]],axis=1)+1
    rec=dict(best_cost=host(cp.min(a,axis=1)),best_true_cost=host(cp.min(t[b,top],axis=1)),
         retained_real_top=host(matches),first_real_strict_rank=host(pos),top=host(top))
    return rec
def compare(idx,r,v,ids,controls,take,salt):
    n=len(idx)
    good=(r[:,:,0]<1.e70)&(v[:,:,0]<1.e70)
    cost=r[:,:,0];base=v[:,:,0]
    err=cp.where(good,cp.abs(r[:,:,1]-v[:,:,1]),1.e80)
    n1=cp.sum(good,axis=1)
    b=cp.arange(4)
    block=dict(direct=rank(cost,base,take),
        common=host(n1),absolute_error_median=host(err[b,order(err)[b,n1//2]]),
        real_score_at_best_valid=host(v[b,cp.argmin(cp.where(good,cost,1.e80),axis=1),1]),
        real_feasible_seen=host(cp.sum(good&(v[:,:,2]>=0.),axis=1)),
        real_feasible_kept=host(cp.sum(good&(v[:,:,2]>=0.)&(r[:,:,2]>=0.),axis=1)),
        real_below_00430=host(cp.sum(good&(v[:,:,1]<.0043),axis=1)),references=[])
    # Replay the hashed quota from j6pick, with no catalogue substitutions.
    i=cp.arange(n,dtype=cp.int32)
    stripe=(i-(i//take)*31-salt)%take
    h=cp.arange(take)[:,None]==stripe[None,:]
    win=cp.argmin(cp.where(h[None,:,:],cost[:,None,:],1.e85),axis=2)
    bid=cp.arange(4)[:,None];mask=cost[bid,win]<1.e70
    glass=idx[win]
    match=cp.all(glass[:,:,None,:]==glass[:,None,:,:],axis=3)
    dup=cp.any(match&mask[:,None,:]&(cp.arange(take)[None,:]<cp.arange(take)[:,None]),axis=2)
    used=cp.where(mask,base[bid,win],1.e80)
    block.update(stripes=host(win),filled=host(cp.sum(mask,axis=1)),
               distinct_pairs=host(cp.sum(mask&~dup,axis=1)),
               true_cost_after_stripes=host(cp.min(used,axis=1)))
    for j in range(len(ids)):
        have=cp.all(idx==ids[j],axis=1)
        accepted=cp.any(mask&have[win],axis=1)
        val=cp.min(cp.where(have[None,:],cost,1.e80),axis=1)
        oracle=cp.min(cp.where(have[None,:],base,1.e80),axis=1)
        probe=controls[:,j,0]
        block['references'].append(dict(pool_rows=cp.sum(have).item(),pool_best=host(val),
              pool_rank=host(cp.where(val<1.e70,1+cp.sum(cost<val[:,None],axis=1),-1)),
              pool_exact_best=host(oracle),selected=host(accepted),added_reference=host(controls[:,j]),
              hypothetical_rank=host(cp.where(probe<1.e70,1+cp.sum(cost<probe[:,None],axis=1),-1))))
    pulse(force=True)
    return block
def main(a):
    target=Path(a.out)
    if target.exists():raise FileExistsError(target)
    d.module=Switch
    labels,cat,*_=d.inputs()
    seeds,G,idx=pool(a.pool,labels,cat)
    refs=[d.read('models/'+k+'.json') for k in a.controls]
    ids=ints([[labels.index(x) for x in pair['ids']] for pair in refs])
    original=transfer([v['z'] for v in refs])
    z,g,q=start(a.charts,seeds,G);n=len(seeds)
    z0,g0,q0=start(a.charts,original,cat[ids].reshape((-1,6)))
    doc=dict(start=CLOCK(),device=ident(),params=vars(a),columns='cost score min_slack',
       rows=n,controls=[v['ids'] for v in refs],official=False,meters=METERS,models={})
    print('rank',n,a.charts,flush=True)
    high,meter=real(z,g,q,n,5,6,a.price)
    print('full rays complete',meter,flush=True)
    pilot,m0=real(z0,g0,q0,len(refs),5,6,a.price)
    doc.update(reference_work=meter,control_work=m0)
    for name in ('real','cubic','fifth','light'):
        t=CLOCK()
        if name=='real':v,c,work,verify=high,pilot,meter,m0
        elif name=='light':
            v,work=real(z,g,q,n,3,4,a.price)
            c,verify=real(z0,g0,q0,len(refs),3,4,a.price)
        else:
            m=3 if name=='cubic' else 5
            v,work=jet(z,g,q,n,a.price,m)
            c,verify=jet(z0,g0,q0,len(refs),a.price,m)
        print('rank',name,flush=True)
        rec=compare(idx,v,high,ids,c,a.pairs,a.salt)
        rec.update(start=t,end=CLOCK(),work=work,reference_work=verify)
        doc['models'][name]=rec
        print(name,rec['direct']['retained_real_top'],rec['distinct_pairs'],rec['true_cost_after_stripes'],flush=True)
        target.with_suffix('.part').write_text(json.dumps(doc,allow_nan=False)+'\n')
    target.with_suffix('.part').replace(target)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--pairs',type=int,default=24)
    p.add_argument('--salt',type=int,default=521)
    p.add_argument('--price',type=float,default=.8)
    p.add_argument('--charts',nargs=4,type=int,choices=d6move.CHARTS,default=[10,0,1,3])
    p.add_argument('--pool',nargs='+',default=['d6gpu_secant1','d6gpu_conj1','d6gpu_simp1','d6gpu_simp3'])
    p.add_argument('--controls',nargs='+',default=['d5_bestApex','d5_bphUpper','r3fit90103','r3fit90105'])
    main(p.parse_args())

