"""Single-worker reference and validation of the catalogue proposals."""
import ctypes as ct, os, subprocess,hashlib,time
from d5_map import *
import d4_opt as native
from functools import lru_cache
@lru_cache(None)
def build():
    cs='d5_drive.cpp'
    h=hashlib.sha256(b''.join(Path(fn).read_bytes()for fn in (cs,'d5_quartic.h','d5_propose.cu'))).hexdigest()[:15]
    f=Path('runs/d5_'+h+'.so')
    if not f.exists():
        subprocess.run(['g++','-O3','-fno-fast-math','-std=c++17','-ffp-contract=off','-march=native','-fPIC','-shared',cs,'-o',str(f)],check=True)
    lib=ct.CDLL(str(f)).generate_cpu
    p=ct.c_void_p;d=ct.c_int
    lib.argtypes=[p,p,d,d,d,d,d,p,p,p,p,p,p,d];lib.restype=None
    return lib

def gen(epoch,seed,slot,limit=None,step=32768):
    ids=unique.astype(np.int32);cat=np.ascontiguousarray(G,float)
    N=min(limit or len(ids)**2,len(ids)**2)
    cap=4*step
    stats=np.zeros(16,np.int32)
    x=np.empty((cap,9));I=np.empty((cap,2),np.int32);s=np.empty(cap,np.int32)
    meta=np.empty((cap,12))
    func=build()
    for base in range(0,N,step):
        b=min(N-base,step)
        size=np.zeros(1,np.int32)
        func(cat.ctypes.data,ids.ctypes.data,b,base,epoch,seed,len(ids),x.ctypes.data,I.ctypes.data,s.ctypes.data,meta.ctypes.data,stats.ctypes.data,size.ctypes.data,slot)
        n=int(size[0])
        assert n<=4*b
        yield n,x[:n],I[:n],s[:n],meta[:n],stats

def check(dst='d5_host',mode='6',lim='0',slot='-1',seed='62663'):
    t=time.monotonic()
    sel=[];count=ok=0;err=[]
    for k,x,i,s,h,stats in gen(int(mode),int(seed),int(slot),int(lim)):
        if not k:continue
        for z,j,r in zip(x[:3],i[:3],h[:3]):
            n,m=G[j,1]
            targets=forward(n,m,r[5],*r[:3],z[3]*10/(100+z[-1])/n,z[4]*10/(100+z[-1]),z[5]*10/(100+z[-1])/m)[0]
            if min(z[3],z[5])>.200001 and z[4]>1.e-6:err.append(float(np.linalg.norm(np.array(targets)-r[6:10])))
        val,a=native.batch(x,i,s,2,3,0,0.,.4,.55)
        count+=k;ok+=int((val<1.e9).sum())
        ix=np.argsort(val)[:8]
        sel.extend((float(val[u]),j.tolist(),l.tolist(),w.tolist(),int(q))for u,j,l,w,q in zip(ix,i[ix],x[ix],h[ix],s[ix]))
    print('sample',mode,stats.reshape((2,8))[:,:4],count,ok,'maxerr',max(err,default=0.),'time',time.monotonic()-t)
    best=sorted(sel)[:6]
    for u in best[:2]:print(u[0],[names[f]for f in u[1]],np.round(u[3],5),u[4])
    Path('runs/'+dst+'.json').write_text(json.dumps(dict(mode=int(mode),seed=int(seed),slot=int(slot),lim=int(lim),stats=stats.tolist(),count=count,valid=ok,
            maxerr=max(err,default=0.),nerr=len(err),best=best,elapsed=time.monotonic()-t),indent=1)+'\n')
if __name__=='__main__':check(*sys.argv[1:])
