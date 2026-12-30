"""Paired low-grid experiment on both roots of the six-row inverse.
Use identical stop labels and glass choices in each arm. Stop 10 cannot
start behind a negative first surface. Invalid branches are tracked.
"""
from d5_sixrow import *
import d5_fit as fit
def run(tag='d5_sixpair',src='d5_sixrow',cap='42',slots='10,0,1,2,3,4,11'):
    assert host and not Path('models/'+tag+'.npz').exists()
    t=time.monotonic()
    data=Path('runs/'+src+'.npz')
    a=np.load(data)
    top=int(cap);A=a['ref'];B=a['z'];I=a['I']
    assert A.shape==B.shape and len(I)==len(A)
    info=dict(src=src,digest=hashlib.sha256(data.read_bytes()).hexdigest(),count=len(A),
        distinct=len(np.unique(I,axis=0)),cap=top,hardware='CPU FP64',slots=slots,trials=[],fit=[])
    p=[]
    for slot in map(int,slots.split(',')):
        S=np.full(len(I),slot,np.int32)
        U=assess0(A.copy(),I,S,2,4)
        V=assess0(B.copy(),I,S,2,4)
        ok=(U[:,0]<1.e8)&(V[:,0]<1.e8)
        ix=np.flatnonzero(ok)
        def title(x):
            return dict(traced=int(sum(x[:,0]<1.e8)),first_pass=int(sum((x[:,0]<1.e8)&(x[:,2]>-1.e-7))),
                best=float(x[:,0].min()))
        row=dict(slot=slot,both=int(sum(ok)),base=title(U),sibling=title(V))
        if not len(ix):
            info['trials'].append(row);continue
        # Symmetric union of seeds at the same ceiling per stop, incl.
        # some strong siblings whose parents are weak.
        order=np.unique(np.r_[ix[np.argsort(U[ix,0])[:top]],ix[np.argsort(V[ix,0])[:top]]])
        label=np.column_stack((order,S[order]))
        p.append(label);row.update(paired=len(order),wins=int(sum(V[ix,0]+1.e-8<U[ix,0])),
           losses=int(sum(U[ix,0]+1.e-8<V[ix,0])))
        info['trials'].append(row)
        print(slot,len(ix),len(order),row['base']['best'],row['sibling']['best'],flush=True)
    ind,s=np.concatenate(p).T
    l=len(s);sel=np.tile(ind,2)
    x=np.concatenate((A[ind],B[ind])).copy(order='C')
    i=I[sel];ss=np.tile(s,2);side=np.repeat([0,1],l)
    info['pairs']=l;ledger={}
    for j,(n,m,k,mu,d,_)in enumerate(fit.paired):
        cost,meta=fit.batch(x,i,ss,n,m,k,mu,d,eps=1.e-5 if j<2 else 1.e-6)
        a0,a1=cost.reshape(2,l)
        both=(a0<1.e8)&(a1<1.e8)
        name='stage'+str(j)
        ledger[name]=np.column_stack((sel,ss,side,cost,meta[:,26:31]))
        row=dict(stage=j,grid=[n,m],limit=k,base=float(a0.min()),other=float(a1.min()),
            calls=meta[:,30].reshape(2,l).sum(1).astype(int).tolist(),both=int(sum(both)),
            wins=int(sum(both&(a1+1.e-8<a0))),losses=int(sum(both&(a1>a0+1.e-8))),wall=time.monotonic()-t)
        info['fit'].append(row);print(row,flush=True)
    ix=np.argsort(cost,kind='stable')
    np.savez_compressed('models/'+tag+'.npz',z=x[ix],I=i[ix],s=ss[ix],cost=cost[ix],meta=meta[ix],
        group=side[ix],source=sel[ix])
    np.savez_compressed('runs/'+tag+'_ledger.npz',**ledger)
    info['checks']=[fit.assess(x,i,ss,ix[side[ix]==q][:10])for q in range(2)]
    info['elapsed']=time.monotonic()-t
    Path('runs/'+tag+'.json').write_text(json.dumps(info,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
