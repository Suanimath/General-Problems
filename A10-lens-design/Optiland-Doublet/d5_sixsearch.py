"""All-colour inverse charts over real ordered glass pairs.
The reference sets the output row in units of its focal length. No
fictitious shell or interpolated glass survives in the recovered geometry.
"""
from d5_sixrow import *
def srcdata(key):
    x,L,side,stage,sc=seeds(key)
    a,b,c=spectral_matrices(x,L,side,stage)
    b[0,1]=[0.,1.]
    f=x[8]+100.
    return dict(key=key,x=x,L=L,side=side,stage=stage,f=f,score=sc,order=np.sign(a[0,0]),
        mat=b[0],P=shape0(x)[0],d=a[0],chart=chart_forward(x,L)[0])
def new_shape(d,L,meth):
    x=d['x'];la,Gc=d['P']
    if meth=='fixed':return np.tile(d['P'],(len(L),1))
    if meth.startswith('rand'):
        seed=int(meth[4:])
        r=np.random.default_rng(seed)
        a=r.normal(0.,1.,(len(L),2))
        return np.column_stack((la+.12*a[:,0],Gc*np.exp(a[:,1]*.9)))
    if meth.startswith('slide'):
        a,b=map(float,meth[5:].split(':'))
        return np.tile([la+a,Gc*b],(len(L),1))
    if meth=='air':
        # Scale each central curvature to match its Gaussian power
        # at the d line. Only possible with nonzero index differences.
        parent=d['L'];o=1.+(1.-d['stage'])*(parent[d['side'],1]-1.)
        n,m=L[:,:,1].T
        f=(parent[0,1]-o)/(n-1.);g=(parent[1,1]-o)/(m-1.)
        return np.column_stack((la*g/f,Gc*f/o))
    if meth=='slope':
        n,m=L[:,:,1].T
        u=(1.-1./d['L'][0,1])/(1.-1./n)
        v=(1.-1./d['L'][1,1])/(1.-1./m)
        return np.column_stack((la*v/u,Gc*u))
    assert d['stage']==1.
    y=aim(dict(d,slot=10),L,meth)
    with np.errstate(invalid='ignore',divide='ignore'):
        return np.column_stack((y[:,2],(y[:,2]+y[:,3]-1.)/y[:,2]))
def grid(d,I,ids,method,group,cap,slot=-1):
    mat=G[I];shape=new_shape(d,mat,method)
    idx,Y,br,diag=inverse6(d['mat'],mat,shape)
    with np.errstate(all='ignore'):ok=viable(Y,I[idx],d['f'])
    both=int(sum(np.bincount(idx[ok],minlength=len(I))>1))
    ix=idx[ok];Y=Y[ok]
    X=recover(Y,I[ix],d['f'])
    slotvec=np.where(X[:,0]>=0.,10,0).astype(np.int32)if slot<0 else np.full(len(X),slot,np.int32)
    err=np.max(abs(measures(X,mat[ix])-d['mat']),axis=(1,2))
    valid=np.isfinite(err)&(err<2.e-7)
    R=assess0(X[valid],I[ix[valid]],slotvec[valid],2,4)
    sel=ix[valid];alive=R[:,0]<1.e8
    stats=[len(I),len(idx),len(Y),both,int(valid.sum()),int(alive.sum()),int(sum(alive&(R[:,2]>-1.e-7))),
           int(sum(R[:,0]<.005)),int(sum(alive&(R[:,1]<.00430)))]
    meta=np.column_stack([ids[sel],shape[sel],br[ok][valid],err[valid],diag[sel]])
    return keep((X[valid],I[sel],slotvec[valid],np.full(len(sel),group),R,meta),cap),np.array(stats)
def run(tag='d5_sixA',keys='d5_bestApex,mix2',sample='49152',cap='80',seed='12415',
     modes='fixed,air,small,edge,back,skew,edge:1:1,slope',slot='-1',exclude='1',order='0'):
    assert not Path('models/'+tag+'.npz').exists()
    info=dict(start=time.monotonic(),device='CPU' if host else 'CUDA',keys=keys,seed=int(seed),
        sample=int(sample),cap=int(cap),exclude=int(exclude),order=int(order),slot=int(slot),runs=[],
        tally=['pairs','roots','broad geometry','both viable','within tolerance','traced','initial feasible','lt5','lt43'])
    q=int(sample);N=int(cap);s=int(slot);exc=load('d5_bestApex')[1]
    packs=[]
    for ia,key in enumerate(keys.split(',')):
        d=srcdata(key)
        armorder=int(order)if int(order) else int(d['order'])
        pa=pairs(armorder)
        ids=np.arange(len(pa))if not q or q>=len(pa)else np.random.default_rng(int(seed)+ia).choice(len(pa),q,replace=False)
        if int(exclude):
            b=pa[ids];ids=ids[(b!=exc).any(1)&(G[b]!=d['L']).any((1,2))]
        sig=hashlib.sha256(ids.tobytes()).hexdigest()
        for method in modes.split(','):
            t=time.monotonic();group=len(info['runs']);total=np.zeros(9,np.int64)
            a=None
            for start in range(0,len(ids),24576):
                ix=ids[start:start+24576]
                v,n=grid(d,pa[ix],ix,method,group,2*N,s);total+=n
                if len(v[0]):a=merge(a,v,4*N)
            best=None;err=None;cnt=0
            if a is not None:
                a=keep(a,N);packs.append(a)
                best=float(a[4][:,0].min());cnt=len(a[0])
                err=float(a[5][:,4].max())
            info['runs'].append(dict(group=group,key=key,source=float(d['score']),air=d['P'].tolist(),
                target=d['mat'].tolist(),mode=method,order=armorder,indices=sig,counts=total.tolist(),
                best=best,kept=cnt,replay=err,wall=time.monotonic()-t))
            print(key,method,total.tolist(),cnt,best,round(time.monotonic()-t,2),flush=True)
            if packs:commit(tag,info,packs)
    if not packs:
        info.update(retained=0,elapsed=time.monotonic()-info['start'])
        Path('runs/'+tag+'.json').write_text(json.dumps(info,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
