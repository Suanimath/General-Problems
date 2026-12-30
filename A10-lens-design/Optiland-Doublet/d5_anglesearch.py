"""Candidates from exact FC inversion and d-line incidence at all surfaces."""
from d5_angular import *
def angular_block(raw,I,ids,group,cap,slot,mode=1):
    r,y,v=solve(raw,mode!=0,mode==2,not host)
    tally=np.bincount(v,minlength=9)
    ok=viable(y[:,:10],I[r],raw[r,12])
    r=r[ok];y=y[ok]
    X=recover(y,I[r],raw[r,12])
    S=np.full(len(X),slot,np.int32)
    R=assess0(X,I[r],S,2,4)
    valid=R[:,0]<1.e8
    counts=np.r_[tally,len(y),sum(valid),sum(valid&(R[:,2]>=-2.e-7)),sum(R[:,0]<.005),sum(valid&(R[:,1]<.00430))]
    meta=np.column_stack([ids[r],raw[r,6:],y[:,10:16],y[:,-1]])
    return keep((X,I[r],S,np.full(len(r),group),R,meta),cap),counts
def run(tag='d5_angPilot',keys='d5_bestApex,mix2',sample='18816',cap='64',seed='68413',
        methods='fixed,r2,normal,marginal,cubic,kick,chief,pupil,front',slot='10',exclude='1',how='1'):
    assert not Path('models/'+tag+'.npz').exists()
    N=int(cap);q=int(sample)
    info=dict(start=time.monotonic(),device='CPU' if host else 'CUDA',keys=keys,modes=methods,slot=int(slot),
             sample=q,cap=N,seed=int(seed),exclude=int(exclude),how=int(how),runs=[])
    groups=[];pa=pairs(1)
    ix0=load('d5_bestApex')[1]
    for j,key in enumerate(keys.split(',')):
        ref=anchor(key);sg=1 if ref['p'][0]>0 else -1
        assert sg==1
        ids=np.arange(len(pa))if not q or q>=len(pa) else np.random.default_rng(int(seed)+j).choice(len(pa),q,replace=False)
        for variant in methods.split(','):
            a=None;count=np.zeros(14,np.int64);idx=len(info['runs'])
            tic=time.monotonic()
            meth=variant.split(':');gain=1. if len(meth)<2 else float(meth[1])
            for start in range(0,len(ids),32768):
                rows=ids[start:start+32768];ii=pa[rows]
                if int(exclude):
                    ok=(ii!=ix0).any(1)&(G[ii]!=ref['L']).any(axis=(1,2))
                    rows=rows[ok];ii=ii[ok]
                mat=scene_aim(ref,G[ii],meth[0],gain)
                if len(meth)>2:mat[:,11]=float(meth[2])/ref['f']
                cur,n=angular_block(mat,ii,rows,idx,N*2,int(slot),int(how))
                count+=n
                if len(cur[0]):a=merge(a,cur,N*4)
            best=None;err=None
            if a is not None:
                a=keep(a,N);groups.append(a)
                best=float(a[4][:,0].min())
                old=a[-1];new,d1=actual(a[0],G[a[1]])
                err=np.r_[np.max(abs(new[:,:4]-old[:,1:5]),0),np.max(abs(d1-old[:,-2]))].tolist()
                assert max(err)<1.e-6,(variant,err)
            row=dict(key=key,source=ref['score'],T=ref['inc'].tolist(),rear=ref['p'].tolist(),mode=variant,group=idx,
                     codes=count[:9].tolist(),counts=count[9:].tolist(),best=best,err=err,
                     retained=len(a[0])if a is not None else 0,elapsed=time.monotonic()-tic)
            info['runs'].append(row)
            print(key,variant,count[0],count[9:].tolist(),best,round(row['elapsed'],2),flush=True)
            if groups:commit(tag,info,groups)
if __name__=='__main__':run(*sys.argv[1:])
