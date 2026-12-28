"""Free the third curvature, rear thickness, fourth curvature and BFD.
Both catalog glasses are allowed to change at once. Only an actual candidate
that passes the original evaluator can be counted as a score."""
from r3_planar import *
from duty import pace
from functools import lru_cache
import cupy as cp


def digest(a):return sha256(a.tobytes()).hexdigest()

def short(v):return {int(a):int(b)for a,b in zip(*np.unique(v,return_counts=True))}


def source():
    p=Path('r3_box.cu').read_text().split('struct Camera')[0]
    p+=Path('r3_exit.cu').read_text().split('struct Sight')[0]
    return p+Path('r3_hinge.cu').read_text()


@lru_cache(None)
def kern():
    mod=cp.RawModule(code=source(),options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    return mod.get_function('projectRear')


class Hinge:
    def __init__(self,key='r3focus',chunk=16384):
        self.key=key;self.chunk=chunk
        a=np.load('runs/r3frontbox.npz');u=read('runs/r3frontbox.json')
        assert u['reference']==key and sha256(Path('runs/r3frontbox.npz').read_bytes()).hexdigest()==u['sha256']
        assert np.array_equal(unique,a['unique']) and np.array_equal(G[unique],a['table'])
        assert np.array_equal(a['rad'],pupil()[1])
        self.tab,self.gl,self.rad=map(cp.asarray,(a['cache'],G,a['rad']))
        P=catalog();self.P=P[:len(P)//2].copy()
        ref=G[load(key)[1]]
        self.refid=int(np.flatnonzero((G[self.P]==ref).all(axis=(1,2))).item())
        d=report(key);v=exact(d);xx=-1/Q(d['prescription']['surfaces'][-1]['radius_mm'])
        self.ref=[v[2],1/v[7],xx*v[5],1/v[5],v[6]/v[5]]
        self.point=np.array([float(a)for a in self.ref])
        print('device',cp.cuda.runtime.getDeviceProperties(0)['name'],'ref',self.refid,self.point)
    def check(self,ids,X):
        rows=X[ids==self.refid]
        assert len(rows)and any(all(Q(float(a))<=v<=Q(float(b))for v,(a,b)in zip(self.ref,x))for x in rows),(len(rows),rows[:2])
        return rows
    def launch(self,ids,Q0=None,cuts=3,level=4):
        rows=[];codes=[]
        assert 0<=level<=16
        kernel=kern()
        for j in range(0,len(ids),self.chunk):
            sl=slice(j,j+self.chunk)
            p=cp.asarray(self.P[ids[sl]]);n=len(p)
            U=cp.zeros((n,5,2))if Q0 is None else cp.ascontiguousarray(cp.asarray(Q0[sl]))
            status=cp.full(n,-99,dtype=cp.int32)
            pace(cp)
            kernel(((n+127)//128,),(128,),(self.tab,self.gl,p,np.int32(n),self.rad,U,status,
                       np.int32(Q0 is None),np.int32(cuts),np.int32(level)))
            vv=status.get()
            if np.min(vv)<0:raise ArithmeticError((short(vv),ids[sl][vv<0][:6]))
            codes.append(vv)
            if not np.all(vv):rows.append(U[vv==0].get())
        code=np.concatenate(codes)
        active=ids[code==0];X=np.concatenate(rows)if rows else np.empty((0,5,2))
        assert np.all(np.isfinite(X[:,:4]))and np.all(X[:,:,0]<=X[:,:,1])
        if Q0 is not None:
            old=Q0[code==0]
            assert np.all(X[:,:,0]>=old[:,:,0])and np.all(X[:,:,1]<=old[:,:,1])
        return active,X,code


def split(ids,X,cols):
    n=len(ids);k=np.arange(n)
    low=X[k,cols,0];high=X[k,cols,1]
    mid=low+.5*(high-low)
    assert ((mid>=low)&(mid<=high)).all()
    Y=np.concatenate((X,X))
    Y[k,cols,1]=mid;Y[k+n,cols,0]=mid
    return np.tile(ids,2),Y


def describe(dev,t0,j,ids,X,code,raw,sel):
    w=X[:,:,1]-X[:,:,0]
    a=dev.check(ids,X)
    v=np.quantile(w[:,:4],[.1,.5,.95,1.],axis=0)
    n=len(np.unique(ids));delta=time.monotonic()-t0
    print('%2d'%j,len(ids),n,np.round(v[1]*[1e3,1e4,1.,1e2],5),short(sel)if sel is not None else '',
          'sec',round(delta,1))
    return dict(j=j,scheduled=len(raw),survive=len(ids),pairs=n,secs=delta,reference=a[:1].tolist(),width=v.tolist(),
             count=short(code),source=digest(raw),bounds=digest(X),status=digest(code),split=short(sel)if sel is not None else None)


def choose(X,method=0):
    w=X[:,:4,1]-X[:,:4,0]
    if method==1:return np.argmax(w/[.016,.0008,3.,.1],axis=1)
    if method==2:return np.argmax(w/[.008,.001,3.,.3],axis=1)
    if method==3:return np.argmax(w/[.01,.001,1.,.3],axis=1)
    return np.argmax(w/[.009,.002,4.,50.],axis=1)


def run(tag='r3hinge',stride=811,depth=10,method=0,keep=0):
    start=time.monotonic();dev=Hinge()
    raw=np.union1d(np.arange(0,len(dev.P),stride),dev.refid);n=len(raw)
    hist=[];out={}
    prior=None;cols=None
    for j in range(depth+1):
        if j:
            cols=choose(X,method)
            raw,prior=split(ids,X,cols)
        ids,X,code=dev.launch(raw,prior,cuts=5 if j==0 else 3,level=3 if j<5 else 5)
        hist.append(describe(dev,start,j,ids,X,code,raw,cols))
        if keep:
            if j:out['c%d'%j]=cols.astype(np.int8)
            out['s%d'%j]=code.astype(np.int8)
        if j==0 or j%4==0:print(short(code),np.round(hist[-1]['width'][2],6))
        if len(ids)>max(300000,n*7)or len(ids)>4100000:break
    np.savez_compressed('runs/'+tag+'.npz',ids=ids,pairs=dev.P[ids],boxes=X,**out)
    doc=dict(stride=stride,depth=depth,completed=j,method=method,reference=dev.key,threshold=LIMIT,log=hist,
             device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':run(*sys.argv[1:2],*map(int,sys.argv[2:]))

