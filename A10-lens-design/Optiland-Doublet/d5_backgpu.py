"""Combined optical row + S / Q / shear / Petzval solver.
The host comparison uses an independently expanded NumPy polynomial and
a fresh forward matrix for the physical observables. GPU only inside GPUQ.
"""
from d5_backscan import *
import d5_backscan as bs
import d5_sagcoma as sc
import ctypes as ct
import functools
@functools.lru_cache(None)
def combined(device):
    src=sc.module_source()+'\n'+Path('d5_affine.h').read_text()
    if device:
        assert not host
        import cupy as cp
        return cp.RawKernel(src,'affine5',options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    f=sc.compile5('affine',src).affine5
    f.argtypes=[ct.c_void_p]*3+[ct.c_int]*2;f.restype=None
    return f
def joined(L,P,goal,nom,kind,device=None):
    if device is None:device=not host
    f=combined(device)
    mode='sqrp'.index(kind);n=len(L)
    goal=np.broadcast_to(goal,(n,4));nom=np.broadcast_to(nom,(n,3,2))
    x=np.ascontiguousarray(np.column_stack([L.reshape(n,6),P,goal[:,[0,1,3]],nom[:,0]-nom[:,2]]),float)
    assert x.shape==(n,14)
    if device:
        import cupy as cp
        X=cp.asarray(x);R=cp.empty((n,6,10),cp.float64);K=cp.empty(n,cp.int32)
        for j in range(0,n,24576):
            count=min(n-j,24576)
            sc.pace(cp)
            f(((count+63)//64,),(64,),(X[j:],R[j:],K[j:],np.int32(count),np.int32(mode)))
        k=K.get()
        i,j=np.nonzero(np.arange(6)[None,:]<k[:,None])
        Y=R[cp.asarray(i),cp.asarray(j)].get()
    else:
        R=np.empty((n,6,10));k=np.empty(n,np.int32)
        f(x.ctypes.data,R.ctypes.data,k.ctypes.data,n,mode)
        i,j=np.nonzero(np.arange(6)[None,:]<k[:,None])
        Y=R[i,j]
    return i,j,Y
def insert(d,L,ids,style,kind,policy):
    if not kind in ('s','q','r','p'):return proposal(d,L,ids,style,kind,policy)
    P=front(d,L,ids,style)
    goal,nom=targets(d,policy)
    i,j,Y=joined(L,P,goal,nom,kind)
    return i,j,Y,None,np.zeros(len(i)),np.zeros(len(i)),P,goal,nom
def verify2(tag='d5_fastKnown',num='16000'):
    X,I=archived(int(num));L=G[I]
    goal=mono(X,I);nom=spectral_matrices(X,L)[1];P=lens1(X,L)
    n=len(I);f=X[:,8]+100.
    report=dict(total=n,on='cpu' if host else 'gpu',compiler=hashlib.sha256(Path('d5_affine.h').read_bytes()).hexdigest(),arms=[])
    for kind in 'sqrp':
        i,j,Y=joined(L,P,goal,nom,kind)
        if not host:
            row,idx,ref=joined(L,P,goal,nom,kind,False)
            assert np.array_equal(i,row) and np.array_equal(j,idx)
            assert np.allclose(Y,ref,atol=1.e-12,rtol=1.e-12,equal_nan=True)
        with np.errstate(all='ignore'):
            a,b,Z,_=solve_line(L,P,goal,nom,kind)
            congruent=np.bincount(i,minlength=n)==np.bincount(a,minlength=n)
            sel=congruent[i]
            yh=Z[congruent[a]]
            er=np.nan_to_num(np.max(abs(Y[sel]-yh)/(1.+abs(yh)),axis=1),nan=1.e80)
            sol=recover(Y,I[i],f[i])
            dx=np.max(abs(sol[:,:6]-X[i,:6])/(1.+abs(X[i,:6])),axis=1)
            best=np.full(len(X),np.inf)
            np.minimum.at(best,i,np.nan_to_num(dx,nan=np.inf))
            valid=viable(Y,I[i],f[i])
            ix=i[valid];x=sol[valid]
            h=mono(x,I[ix]);y=spectral_matrices(x,L[ix])[1]
            test=np.max(abs((y[:,0]-y[:,2])-(nom[ix,0]-nom[ix,2])),axis=1)
            e=h-goal[ix]
            if kind=='r':
                U=inputs(L[ix],P[ix]);res=U[:,3]*e[:,1]-U[:,4]*e[:,0]
            else:res=e[:,{'s':0,'q':1,'p':3}[kind]]
            test=np.maximum(test,abs(res))
        info=dict(kind=kind,roots=len(i),ref=len(a),agree=int(congruent.sum()),
                  error=np.quantile(er,[.5,.99,.999]).tolist(),known=int(sum(best<1.e-7)),
                  first=float(best[0]),viable=len(x),replay=int(sum(test<1.e-6)))
        print(kind,info,flush=True)
        assert info['known']>.97*n and info['agree']>.97*n and best[0]<1.e-7
        report['arms'].append(info)
    Path('runs/'+tag+'.json').write_text(json.dumps(report,indent=1)+'\n')
def explore(tag='d5_flashScan',keys='d5_bestApex,mix2',sample='14000',cap='64',seed='19721',
            methods='fixed|s,fixed|q,fixed|r,fixed|p,power|s,power|q,lens|q,prism|q',
            slot='-1',exclude='1',order='0'):
    prev=bs.proposal
    try:
        bs.proposal=insert
        bs.run(tag,keys,sample,cap,seed,methods,slot,exclude,order)
    finally:bs.proposal=prev
def work(tag='d5_flashG',keys='d5_bestApex,mix2',sample='0',cap='192',quota='112',
         methods='fixed|s,fixed|q,fixed|r,fixed|p,power|s,power|q,lens|q,prism|q'):
    assert not host and not Path('models/'+tag+'.npz').exists()
    from d5_atlasrun import equal
    verify2(tag+'Test','16000')
    explore(tag,keys,sample,cap,'19721',methods,'-1','1','1')
    equal(tag,tag+'Equal',int(quota))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
