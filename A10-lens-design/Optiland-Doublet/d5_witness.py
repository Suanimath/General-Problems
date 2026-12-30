"""Directed individual-ray witnesses for otherwise inconclusive boxes.
Never convert an interval failure to a physical rejection.
"""
from d5_sagfield import *
import ctypes as ct
def code():
    return rawsrc()+'\n'+Path('d5_invalid.h').read_text()
def aperture(n):
    p=pupil()[0]
    assert p.shape==(1024,3)
    # First probe all outer meridional rays, then progress inwards.
    j=np.arange(64);rank=np.lexsort((j,1.-abs(np.sin(j*np.pi/32.))))
    seq=(64*np.arange(15,-1,-1)[:,None]+rank).ravel()
    assert len(np.unique(seq))==1024
    seq=seq[:n]
    out=np.repeat(p[seq],2,axis=1)
    return np.ascontiguousarray(out,float),seq
def witness(T,I,boxes,f,n=16):
    ts,seq=aperture(n);src=code()
    lib=build(src,False);func=lib.witness5;ptr=ct.c_void_p
    func.argtypes=[ptr]*5+[ct.c_int]*2+[ptr]*3;func.restype=None
    x,mat,theta,sel,geo=[np.ascontiguousarray(v,float)for v in (T,G,pupil()[2],f,boxes)]
    idx=np.ascontiguousarray(I,np.int32);Y=np.zeros((len(idx),6))
    assert sel.shape==idx.shape==geo.shape==(len(idx),2)
    func(*[a.ctypes.data for a in [x,mat,idx,theta,ts]],len(ts),len(idx),sel.ctypes.data,geo.ctypes.data,Y.ctypes.data)
    yes=Y[:,0]>0
    assert np.all(Y[yes,5]<0.)and np.all(Y[yes,4]<=Y[yes,5])
    Y[yes,3]=seq[Y[yes,3].astype(int)]
    return Y
def sample(tag='d5_witness',src='d5_sagFieldB',stage='5',n='24'):
    root=Path('runs')/(src+'_blocks')
    with np.load(root/('level%03d.npz'%int(stage)))as a:
        k=a['flags']>=90
        ids,br,f=[a[q][k]for q in ('ids','branch','f')]
    T,cat,anchor=allrows()
    d=json.loads(Path('runs/d5_sagCertB.json').read_text())
    with np.load('runs/d5_sagCertB.npz')as a:
        q=a['ids']*4+a['branch']
        assert len(np.unique(q))==len(q)
        vals=a['info'][:,:2];t=np.argsort(q)
        ix=t[np.searchsorted(q[t],ids*4+br)]
        assert np.array_equal(q[ix],ids*4+br)
        raw=vals[ix]
    Y=witness(T,cat[ids],raw,f,int(n))
    stats=hist(Y[:,0].astype(int));bad=Y[:,0]==0.
    _,i=np.unique(np.column_stack([ids,br]),axis=0,return_index=True)
    allf=np.tile([99.,101.],(len(i),1))
    broad=witness(T,cat[ids[i]],raw[i],allf,int(n))
    coord=Path('runs/'+tag+'.npz')
    np.savez_compressed(coord,ids=ids,branch=br,scale=raw,interval=f,out=Y,unique=i,allf=broad)
    cfg=dict(source=src,stage=int(stage),pupil=int(n),origin=d['archive'],signature=hashlib.sha256(code().encode()).hexdigest(),
         count=len(ids),records=stats,unique=len(i),broad=hist(broad[:,0].astype(int)),
         unknown=ids[bad][:20].tolist(),archive=hashlib.sha256(coord.read_bytes()).hexdigest())
    print('partial',len(ids),stats,'full range',len(i),cfg['broad'],flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(cfg,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
