"""Screen the whole rear section by axial colours and common image plane."""
from r3_exit import *
from collections import Counter

def short(v):return {int(k):int(b)for k,b in zip(*np.unique(v,return_counts=True))}
def digest(v):return sha256(v.tobytes()).hexdigest()


def log(dev,j,tag,ids,Q,code,init,t0,extra=None):
    saved=dev.check(ids,Q)
    size=Q[:,:,1]-Q[:,:,0]
    s=np.quantile(size,[0.,.5,.95,1.],axis=0)
    r=dict(depth=j,stage=tag,scheduled=len(code),survive=len(ids),pairs=len(np.unique(ids)),hist=short(code),
            source_hash=digest(init),status_hash=digest(code),bounds_hash=digest(Q),
            widths=s.tolist(),reference=saved,extra=extra)
    print(j,tag,len(ids),r['pairs'],short(code),np.round(s[1],7),'sec',round(time.monotonic()-t0,1))
    return r


def start(dev,stride=997):
    n=len(dev.P)//2
    raw=np.union1d(np.arange(0,n,stride),dev.ref_j)
    print('device',cp.cuda.runtime.getDeviceProperties(0)['name'],'initial',len(raw),'ref',dev.ref_j,dev.known)
    ids,Q,code=dev.test(raw,cuts=5,level=6)
    return raw,ids,Q,code


def run(stride=997,depth=6,tag='r3mer'):
    t0=time.monotonic();dev=Exit(chunk=4096)
    n=len(dev.P)//2
    raw,ids,Q,code=start(dev,stride)
    hist=[log(dev,0,'cover',ids,Q,code,raw,t0)]
    for j in range(depth+1):
        if j:
            width=Q[:,:,1]-Q[:,:,0]
            sel=(width[:,1]>.21*width[:,0]/.0002).astype(int)
            ins,Q0=divide(ids,Q,sel)
            ids,Q,code=dev.test(ins,Q0,cuts=2,level=3)
            hist.append(log(dev,j,'cover',ids,Q,code,ins,t0))
        inp=ids
        ids,Q,code=dev.test(inp,Q,cuts=1,level=16,name='axismerit')
        hist.append(log(dev,j,'meridian',ids,Q,code,inp,t0))
        if len(ids)>860000 or j>1 and len(ids)>22000//stride+4000 and stride>1:break
    np.savez_compressed('runs/'+tag+'.npz',ids=ids,boxes=Q,pairs=dev.P[ids])
    doc=dict(stride=stride,depth=depth,completed=hist[-1]['depth'],reference=dev.key,known=dev.known.tolist(),
          shape=dev.X[:5].tolist(),omitted_reverse=n,threshold=LIMIT,log=hist,
          device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])

