"""Turn surviving *boxes* into actual glass prescriptions. One set of
searches holds the first two faces fixed, the other can move them. A common
focal length, true thickness and single defocus are used throughout.
All steps and selection including dense evaluation on GPU.
"""
from r3_focal import *
from base import NC


def opt(z,i,s,cols,stages,eps=3.e-6):
    from gpu import cp,grids,mod,merit
    z=cp.asarray(z.copy());g=cp.asarray(G[i]);S=cp.asarray(s)
    B=len(z);D=len(cols);mask=cp.asarray(cols)
    eye=cp.diag(cp.asarray([1.,1.,1.,.35,1.,.35,1.,2.,.025])[mask])
    for k,mu,steps in stages:
        lam=cp.full(B,1.e-7)
        for it in range(steps):
            pace(cp)
            y=grids(z,g,S,k,eps,True)
            f=y[:,0];J=y[:,1:,:-NC][:,mask];T=y[:,1:,-NC:][:,mask]
            A=J@J.transpose(0,2,1)+lam[:,None,None]*eye
            rhs=cp.concatenate((-J@f[:,:-NC,None],T),axis=2)
            w=cp.linalg.solve(A,rhs)
            H=T.transpose(0,2,1)@w
            rhs=cp.ascontiguousarray(f[:,-NC:]+H[:,:,0])
            M=cp.ascontiguousarray(H[:,:,1:])
            dual=cp.empty_like(rhs)
            mod.get_function('dual')((B,),(32,),(M,rhs,dual,np.int32(14),np.float64(1/mu**2),np.int32(NC)))
            step=w[:,:,0]-(w[:,:,1:]@dual[:,:,None])[:,:,0]
            trial=z.copy();trial[:,mask]+=step
            trial[:,8]=cp.clip(trial[:,8],-1.+eps,1.-eps)
            f2=grids(trial,g,S,k,eps)[:,0]
            v=merit(f,mu);u=merit(f2,mu)
            take=(u<v)
            z=cp.where(take[:,None],trial,z)
            lam=cp.clip(lam*cp.where(take,.26,5.),1.e-15,.01)
    pace(cp)
    out=grids(z,g,S,5,0.)[:,0]
    val=cp.linalg.norm(out[:,:-NC],axis=1)*1.e3
    vio=cp.max(out[:,-NC:],axis=1)
    return z.get(),val.get(),vio.get()


def seeds(tag):
    inp=np.load('runs/'+tag+'.npz')
    p,X,ids=[inp[k]for k in ('pairs','boxes','ids')]
    assert np.all(X[:,3,0]>0)and np.all(np.isfinite(X)) and np.array_equal(catalog()[ids],p)
    start=load('r3focus')[0]
    t=X.mean(axis=-1)
    z=np.tile(start,(len(t),1))
    z[:,2]=100.*t[:,0];z[:,5]=.1/t[:,3]
    z[:,6]=10.*t[:,4]/t[:,3]
    z[:,8]=np.clip(1./t[:,1]-100.,-.999997,.999997)
    return ids,p,z


def fit(tag='r3reskew2',out='r3rearfit'):
    import cupy as cp
    t=time.monotonic()
    ids,p,z=seeds(tag)
    n=len(ids)
    s=np.full(n,10,dtype=np.int32)
    print('device',cp.cuda.runtime.getDeviceProperties(0)['name'],z.dtype,'boxes',n)
    stages=[(2,6.,12),(4,320.,10),(5,4000.,4)]
    tri=[2,5,6,8]
    data=dict(ids=ids,p=p,s=s,raw=z);rows=[]
    for name,cols in [('fixed',tri),('free',[0,1,2,3,4,5,6,8])]:
        q,r,v=opt(z,p,s,cols,stages)
        if name=='fixed':
            keep=[0,1,3,4,7]
            assert np.array_equal(q[:,keep],z[:,keep])
        for k in np.unique(ids):
            valid=np.where((ids==k)&(v<=0.)&np.isfinite(r))[0]
            if not len(valid):
                print('infeasible',k,np.min(v[ids==k]));continue
            j=valid[np.argmin(r[valid])]
            rows.append(dict(id=int(k),arm=name,seed=int(j),surviving=int((ids==k).sum()),
                       glass=[names[l]for l in p[j]],f=float(100+q[j,8]),gpu_score=float((r[j]/20.)**2)))
            print(rows[-1])
        data.update({name+'_z':q,name+'_rms':r,name+'_constraint':v})
    np.savez_compressed('runs/'+out+'.npz',**data)
    doc=dict(source=tag,box_count=n,seconds=time.monotonic()-t,stages=stages,
             device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),results=rows)
    Path('runs/'+out+'.json').write_text(json.dumps(doc,indent=2)+'\n')


def evaluate(tag='r3rearfit'):
    from r3_outcome import certify
    a=np.load('runs/'+tag+'.npz')
    doc=read('runs/'+tag+'.json')
    records=[]
    for j,row in enumerate(doc['results']):
        k=row['seed']
        z=a[row['arm']+'_z'][k];i=a['p'][k]
        q=certify(tag+str(j),z,i,10)
        if q['eligible']:assert abs(row['gpu_score']-q['score'])<1.e-7
        records.append(dict(**row,validation=q))
    Path('runs/'+tag+'_locked.json').write_text(json.dumps(records,indent=2)+'\n')
    for key in ['fixed','free']:
        w=[(r['validation']['score'],r['id']) for r in records if r['arm']==key and r['validation']['eligible']]
        print(key,sorted(w))


if __name__=='__main__':
    if sys.argv[1:2]==['eval']:evaluate(*sys.argv[2:])
    else:fit(*sys.argv[1:])

