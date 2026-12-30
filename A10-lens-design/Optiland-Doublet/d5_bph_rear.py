"""Fixed physical BPH5 entrance and stop. Free gap and full rear
D-ZPK1A-25. Use the original directed compact intervals and shared
field tests. Exclusion ceiling is ABOVE d5_bestApex.
A non-empty final union is always unresolved pending CPU tail checks.
"""
import os
if os.environ.get('DEVICE_RMS')!='gpu':raise RuntimeError('GPUQ only')
from d5_rears import *
cp.get_default_memory_pool().set_limit(size=680*1024**2)
threshold=.0043005729001
class Single(Field):
    level=0
    def extra(self,x,c,b):
        if self.level==0:return
        if self.level==1:return AX.extra(self,x,c,b)
        Field.extra(self,x,c,b)
    def apply(self,Y,args):
        rounds,probes,axis,rays,view,relax=args
        self.rings=axis
        self.level=2 if rays else int(bool(axis))
        if rays:self.configure(rays,list(map(int,view)),relax,False,threshold)
        chunk=16384 if not rays else min(2048,max(32,131072//rays))
        return self.contract(Y,rounds,probes,chunk)

def snapshot(path,doc,X):
    tmp=path.with_suffix('.part.npz')
    np.savez_compressed(tmp,boxes=X,metadata=json.dumps(doc))
    tmp.replace(path)

def run(tag='d5_bphRear',domain='d5_bphDomain',depth='6',cap='80000'):
    t=time.monotonic()
    assert int(depth)<=len(path)
    # Regression: check a known case better than the ceiling before
    # allowing the requested, worse BPH reference to be excluded.
    old=Field('d5_domain');delta=old.check0(128)
    lens=Single(domain)
    assert lens.src==old.src and lens.key=='d5_bphUpper'
    lens.points(320)
    z,i,s=load(lens.key)
    assert s==10 and [names[j]for j in i]==['OHARA:BPH5','CDGM:D-ZPK1A-25']
    data=lens.init(tag,ceiling=threshold,depth=int(depth),cap=int(cap),grid=path[:int(depth)])
    data.update(tests=delta,precision='outward FP64',duty=os.environ['RMS_DUTY'])
    key=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    snap=Path('runs/'+tag+'_pending.npz')
    seq=[(l,b,k,a)for l,(n,k,a)in enumerate(path[:int(depth)])for b in range(n+1)]
    data.update(config=key)
    X=lens.arr.copy()
    if snap.exists():
        with np.load(snap)as r:
            data=json.loads(str(r['metadata']));X=r['boxes']
        assert data['config']==key and data['output']==digest(X)
    for l,b,width,args in seq[len(data['history']):]:
        if not len(X):break
        if b and 2*len(X)>int(cap):break
        old=digest(X)
        if b:X,_=cut(X,width)
        n=len(X)
        X,m=lens.apply(X,args)
        if l==0:lens.check(X)
        rec=dict(stage=l,k=b,before=n,after=len(X),from_hash=old,output=digest(X),
                histogram=unique(m),elapsed=time.monotonic()-t)
        data['history'].append(rec)
        data['output']=rec['output']
        if b%5==0 or not len(X)or l>=2:
            print('BPH',l,b,n,'->',len(X),round(rec['elapsed'],2),flush=True)
            snapshot(snap,data,X)
    data.update(hull=edges(X),unresolved=len(X),calls=sum(h['before']for h in data['history']))
    lens.save(X,data)
    print('BPH free rear unresolved',len(X),data['calls'],data['hull'],flush=True)
if __name__=='__main__':run(*sys.argv[1:])
