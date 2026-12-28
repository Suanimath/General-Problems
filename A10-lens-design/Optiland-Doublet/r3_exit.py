"""Interval cover in 1/f and minus thickness times exit curvature.
Those coordinates are compact for each prefix, with no track-length cap.
"""
from r3_focal import *
from hashlib import sha256
from functools import lru_cache
import cupy as cp


@lru_cache(None)
def kernel(name='cover'):
    src='\n'.join(Path(t).read_text()for t in ['r3_box.cu','r3_exit.cu','r3_meridian.cu'])
    module=cp.RawModule(code=src,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    return module.get_function(name)


class Exit:
    def __init__(self,key='r3focus',dr=0.,chunk=16384):
        self.key=key
        self.X=X=arrays(key,dr)
        nodes,rad,ang=pupil()
        assert ang.shape==(3,2,2)and rad.shape==(16,3) and np.all(rad[:,2]>0.)
        self.x,self.glass,self.ang,self.rad=map(cp.asarray,(X,G,ang,rad))
        self.chunk=chunk
        self.P=catalog()
        self.inp=None
        self.ref=G[load(key)[1]]
        j=np.flatnonzero((G[self.P[:len(self.P)//2]]==self.ref).all(axis=(1,2)))
        assert len(j)==1
        self.ref_j=int(j[0])
        d=report(key);rows=d['prescription']['surfaces']
        x=-1./rows[-1]['radius_mm']
        self.known=np.array([1./d['constraints'][0]['value'],rows[-2]['thickness_after_mm']*x,
                                   1.+x*rows[-1]['thickness_after_mm']])
        assert 0.<self.known[0]<.011
    def test(self,indices,inputs=None,cuts=3,level=6,name='cover'):
        assert 0<=level<=18
        keep=[];values=[];codes=[]
        for j in range(0,len(indices),self.chunk):
            pace(cp)
            sl=slice(j,j+self.chunk)
            ii=indices[sl]
            i=cp.asarray(self.P[ii])
            N=len(i)
            z=cp.zeros((N,3,2))if inputs is None else cp.ascontiguousarray(cp.asarray(inputs[sl]))
            c=cp.full(N,-10,dtype=cp.int32)
            kernel(name)(((N+127)//128,),(128,),(self.x,self.glass,i,np.int32(N),self.ang,self.rad,z,c,
                   np.int32(inputs is None),np.int32(cuts),np.int32(level)))
            cc=c.get()
            if np.any(cc<0):raise ArithmeticError((ii[cc<0][:5],np.unique(cc,return_counts=True)))
            codes.append(cc)
            good=np.flatnonzero(cc==0)
            if len(good):
                keep.append(ii[good]);values.append(z[good].get())
        code=np.concatenate(codes)
        if not len(keep):return np.array([],int),np.empty((0,3,2)),code
        ids,Q=np.concatenate(keep),np.concatenate(values)
        assert np.all(Q[:,:,0]<=Q[:,:,1]) and np.isfinite(Q[:,:2]).all()
        return ids,Q,code
    def check(self,ids,Q):
        sel=Q[ids==self.ref_j]
        assert len(sel)>0 and np.any(np.all((sel[:,:,0]<=self.known)&(sel[:,:,1]>=self.known),axis=1)),(sel[:3],self.known)
        return sel.tolist()[:2]


def divide(ids,Q,k):
    # Split one closed interval; children share the exact binary midpoint.
    panel=len(ids)
    y=Q[range(panel),k]
    mid=y[:,0]+.5*(y[:,1]-y[:,0])
    assert np.all((y[:,0]<=mid)&(mid<=y[:,1]))
    a=Q.copy();b=Q.copy()
    a[range(panel),k,1]=mid;b[range(panel),k,0]=mid
    return np.tile(ids,2),np.vstack((a,b))


def run(stride=997,depth=10,tag='r3exit'):
    t0=time.monotonic();dev=Exit()
    n=len(dev.P)//2
    # Reverse order will be excluded identically by isolated power.
    ids=np.union1d(np.arange(0,n,stride),dev.ref_j)
    print('device',cp.cuda.runtime.getDeviceProperties(0)['name'],'initial',len(ids),'ref',dev.ref_j,dev.known)
    prior=None;cnt=0;hist=[];X=dev.X
    for j in range(depth+1):
        if j:
            width=Q[:,:,1]-Q[:,:,0]
            sel=(width[:,1]>.08*width[:,0]/.0002).astype(int)
            inp,prior=divide(ids,Q,sel)
        else:inp=ids.copy()
        ids,Q,code=dev.test(inp,prior,cuts=5 if j==0 else 2,level=6)
        saved=dev.check(ids,Q)
        width=Q[:,:,1]-Q[:,:,0]
        sizes=np.quantile(width,[0.,.5,.95,1.],axis=0)
        h=np.bincount(code).tolist()
        cnt+=len(code)
        r=dict(depth=j,scheduled=len(code),survive=len(ids),pairs=len(np.unique(ids)),hist=h,
              source_hash=sha256(inp.tobytes()).hexdigest(),status_hash=sha256(code.tobytes()).hexdigest(),
              widths=sizes.tolist(),reference=saved)
        hist.append(r)
        print(j,len(ids),r['pairs'],h,np.round(sizes[1],7),'sec',round(time.monotonic()-t0,1))
        if len(ids)>1850000:break
    np.savez_compressed('runs/'+tag+'_cap.npz',ids=ids,boxes=Q,pairs=dev.P[ids])
    doc=dict(stride=stride,depth=depth,completed=len(hist)-1,reference=dev.key,known=dev.known.tolist(),
              cuts=[5,2],ray_tests=6,shape=X[:5].tolist(),reverse_omitted=n,threshold=LIMIT,
              tested=cnt,log=hist,device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    Path('runs/'+tag+'_cap.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])

