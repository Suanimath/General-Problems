"""Remove the six fixed responses and test the three last glass pairs
at each legal stop. Separate the 1st-stage input choices from fitting."""
from d5_chroma import *
from d5_frame import materials,pair
def unfreeze(tag='d5_thaw',src='d5_spotD'):
    p,cat,index=materials()
    ids=np.unique(np.load('runs/'+src+'.npz')['ids'])
    assert len(ids)==3 and index in ids
    I=cat[ids];xr,ir,_=load('d5_bestApex')
    info=dict(start=time.monotonic(),reference='d5_bestApex',source=src,
      indices=ids.tolist(),pairs=[pair(z)for z in I],runs=[])
    f=100.+xr[8];starts=[]
    y,w,c=roots(params(np.broadcast_to(p,(len(ids),8)),I,1),1,gap=True)
    assert np.all(c==1) and np.array_equal(y,np.arange(len(ids)))
    starts.append(('fixed',recover(w,I,f)))
    starts.append(('reference',np.tile(xr,(len(I),1))))
    for mode in [0,2,1]:
        T=np.repeat(spectral_data(xr,G[ir],mode),len(ids),axis=0)
        r,w,c=inverse_fc(raw_fc(T,I),mode)
        ok=viable(w,I[r],f)
        if np.all(np.bincount(r[ok],minlength=len(I))==1):
            starts.append(('exact'+str(mode),recover(w[ok],I,f)))
        else:print('incomplete',mode,r[ok],flush=True)
    out=[]
    for j,(k,X) in enumerate(starts):
        for s in [10,0,1,2,3,4,11]:
            S=np.full(len(I),s,np.int32)
            q=assess0(X,I,S,5,8)
            out.append((X,I,S,np.arange(len(I))*20+s,q,np.column_stack([ids,np.full(len(ids),j)])))
            info['runs'].append(dict(method=k,slot=s,penalty=q[:,0].tolist(),merit=q[:,1].tolist()))
    info.update(starts=[k for k,v in starts])
    print(info['starts'],info['pairs'],flush=True)
    commit(tag,info,out)
if __name__=='__main__':unfreeze(*sys.argv[1:])
