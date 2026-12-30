"""Enumerate every companion found in the cubic validation sample.
A single coarse 2x4 trace at all seven stops for both, then keep a
symmetric short list for each slot. Retain identical ray-call counts.
"""
from d5_sagcoma import *
import d5_chordcam as cam
import d5_fit as fit
def generate(n=24000):
    x,I,tags,src=pools();ids=np.where((abs(x[:,1])>.08)&(abs(x[:,1])<19.))[0]
    ids=np.random.default_rng(9129).choice(ids,min(len(ids),n),replace=False)
    a,k,ss=load('d5_bestApex');x=np.vstack([a,x[ids]]);I=np.vstack([k,I[ids]])
    f=x[:,8]+100.;L=G[I];geom,M,C,T=data(x,L)
    truth=action.moments(x,I)[0][:,:2]*(-2.)*np.column_stack([f*f,f])
    i,j,Y=inverse(L,geom,truth)
    z=recover(Y,I[i],f[i]);err=np.max(abs(z[:,:6]-x[i,:6])/(1.+abs(x[i,:6])),axis=1)
    mask=(err>1.e-5)&viable(Y,I[i],f[i])
    g=i[mask]
    b=z[mask];ii=I[g]
    replay=direct(b,G[ii])
    rel=np.max(abs(replay-truth[g])/(1.+abs(truth[g])),axis=1)
    return x[g],b,ii,np.vstack(([-1,-1],tags[ids]))[g],j[mask],rel,src
def run(tag='d5_sagtwin',n='24000',cap='28',mode='4'):
    assert host
    start=time.monotonic()
    A,B,I,link,j,res,src=generate(int(n))
    assert np.max(res)<1.e-7
    stages=[];packing=[];records={}
    cap=int(cap);mode=int(mode)
    rec=dict(archive=src,pairs=len(I),max_replay=float(np.max(res)),cap=cap,mode=mode,
             device='CPU FP64',trials=[],fit=stages)
    np.savez_compressed('runs/'+tag+'_parents.npz',ref=A,z=B,I=I,source=link,root=j,replay=res)
    for slot in (10,0,1,2,3,4,11):
        s=np.full(len(I),slot,np.int32)
        U=assess0(A.copy(),I,s,2,4)
        V=assess0(B.copy(),I,s,2,4)
        records['first'+str(slot)]=np.column_stack([U,V])
        live=(U[:,0]<1.e8)&(V[:,0]<1.e8)
        ids=np.where(live)[0]
        sub=np.unique(np.r_[ids[np.argsort(U[ids,0])[:cap]],ids[np.argsort(V[ids,0])[:cap]]])
        packing.append(np.column_stack([sub,s[sub]]))
        def agg(x):
            return dict(traced=int(sum(x[:,0]<1.e8)),positive=int(sum((x[:,0]<1.e8)&(x[:,2]>=-1.e-7))),best=float(x[:,0].min()))
        a=dict(slot=slot,base=agg(U),other=agg(V),both=len(ids),kept=len(sub))
        rec['trials'].append(a)
        print(slot,len(ids),len(sub),a['base']['best'],a['other']['best'],flush=True)
    ind,sl=np.concatenate(packing).T
    x=np.vstack([A[ind],B[ind]]);src=np.tile(ind,2);i=I[src];s=np.tile(sl,2).astype(np.int32)
    assert len(x)>0 and x.flags.c_contiguous
    grp=np.repeat([0,1],len(ind));rec['selected']=len(ind)
    for h,(a,b,k,mu,d,_) in enumerate(fit.paired):
        r,t,c=cam.fitcpu(x,i,s,a,b,k,mu,d,1.e-5 if h<2 else 1.e-6,mode)
        assert np.all(t[:,30]==k*(9+(s==4).astype(int))+1)
        r0,r1=r.reshape(2,-1)
        row=dict(level=h,subset=[a,b],steps=k,valid=[int(sum(rr<1.e8))for rr in (r0,r1)],
          best=[float(rr.min())for rr in (r0,r1)],calls=t[:,30].reshape(2,-1).sum(1).astype(int).tolist(),
          delta=cam.cmpstat(r1,r0),elapsed=time.monotonic()-start)
        print(row,flush=True)
        records['stage'+str(h)]=np.column_stack((src,s,grp,r,t[:,26:31],c))
        stages.append(row)
        np.savez_compressed('runs/'+tag+'_ledger.npz',**records)
        Path('runs/'+tag+'.json').write_text(json.dumps(rec,indent=1)+'\n')
    ix=np.argsort(r,kind='stable')
    rec['checks']=[fit.assess(x,i,s,ix[grp[ix]==g][:12]) for g in (0,1)]
    np.savez_compressed('models/'+tag+'.npz',z=x[ix],I=i[ix],s=s[ix],source=src[ix],group=grp[ix],meta=t[ix],cost=r[ix])
    Path('runs/'+tag+'.json').write_text(json.dumps(rec,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
