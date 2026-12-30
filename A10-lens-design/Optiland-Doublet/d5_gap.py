"""Rear family including unbounded gap. Directed interval screening on GPU.
Any surviving cell is unresolved. Splitting and interval selection are inclusive.
"""
from d5_domain import *
from duty import pace
from functools import lru_cache
import cupy as cp,os,time
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def source(extra=''):
    code=Path('r3_box.cu').read_text().split('struct Camera')[0]
    code+=Path('r3_exit.cu').read_text().split('struct Sight')[0]
    code+=Path('r3_hinge.cu').read_text().split('struct GlassPair')[0]
    return code+Path('d5_gap.cu').read_text()+extra
@lru_cache(None)
def make(code):
    return cp.RawModule(code=code,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
def edges(x):
    if not len(x):return []
    return np.column_stack((np.min(x[:,:,0],0),np.max(x[:,:,1],0))).tolist()
def unique(x):
    return {int(k):int(v)for k,v in zip(*np.unique(x,return_counts=True))}
def inside(X,point):
    return np.flatnonzero(np.all((X[:,:,0]<=point)&(X[:,:,1]>=point),1))
def cut(X,scale=(1.,.035,.006,.6,.15),pick=None):
    l,h=X[:,:5].transpose(2,0,1)
    widths=(h-l)/np.asarray(scale)
    if pick is None:pick=widths.argmax(1)
    ids=np.arange(len(X))
    v=l[ids,pick]+.5*(h[ids,pick]-l[ids,pick])
    assert np.all(v>l[ids,pick]) and np.all(v<h[ids,pick])
    Y=np.repeat(X,2,axis=0)
    Y[::2][ids,pick,1]=v;Y[1::2][ids,pick,0]=v
    return Y,pick
class Engine:
    def __init__(self,d='d5_domain',extra=''):
        p=Path('runs/'+d+'.npz')
        r=json.load(open('runs/'+d+'.json'))
        self.key=r['key'];self.info=r
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
        self.u=np.load(p);u=self.u
        self.rad,self.tab,self.p,self.ang=map(cp.asarray,[u['rad'],u['table'],u['prefix'],u['angles']])
        self.arr=u['domain'][None];self.point=u['point']
        self.exact=refpoint(self.key)
        assert np.array_equal(np.array(self.exact,float),self.point)
        for j,lo,hi in [(1.5,.02618592156918,.02618592156920),(3.,.05240777928303,.05240777928306)]:
            a,b=iv.sine_cosine(j)
            assert lo<=(a/b).l<=(a/b).h<=hi
        assert u['table'].shape==(255,2)
        self.src=source(extra)
        self.module=make(self.src)
        self.kernel=self.module.get_function('gap5')
    def init(self,tag,**params):
        return dict(tag=tag,source=hashlib.sha256(self.src.encode()).hexdigest(),inputs=self.info,params=params,
               device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),history=[])
    def check(self,X):
        j=inside(X,self.point)
        assert len(j) and any(all((not np.isfinite(a)or Q(float(a))<=y)and(not np.isfinite(b)or y<=Q(float(b))) for (a,b),y in zip(X[k],self.exact))for k in j),'lost incumbent'
    def extra(self,x,c,b):pass
    def contract(self,X,reps=3,shots=14,chunk=65536):
        flags=np.empty(len(X),np.int32)
        for a in range(0,len(X),chunk):
            pace(cp)
            sl=slice(a,a+chunk)
            x=cp.asarray(np.ascontiguousarray(X[sl]));b=len(x);c=cp.empty(b,cp.int32)
            self.kernel(((b+63)//64,),(64,),(self.tab,self.p,x,c,np.int32(b),np.int32(reps),np.int32(shots)))
            self.extra(x,c,b)
            X[sl]=x.get();flags[sl]=c.get()
        assert not np.any(flags<0),unique(flags)
        Y=X[flags==0]
        assert np.all(Y[:,:,0]<=Y[:,:,1]) and np.isfinite(Y[:,:5,:]).all()
        return Y,flags
    def points(self,n=600,seed=541):
        # Reference and random boxes containing it. This is a regression
        # check against false exclusions, not the coverage argument.
        rng=np.random.default_rng(seed)
        widths=10**rng.uniform(-15,1,(n,6,2))*np.array([1.,.05,.001,3.,.3,80.])[None,:,None]
        X=self.point[None,:,None]+widths*[-1.,1.]
        X[:,:,0]=np.maximum(X[:,:,0],self.arr[:,:,0]);X[:,:,1]=np.minimum(X[:,:,1],self.arr[:,:,1])
        X[0]=[iv.bracket(a).pair()for a in self.exact]
        Y,flags=self.contract(X,4,21)
        assert not np.any(flags),unique(flags)
        assert len(inside(Y,self.point))==n
        print('checks',n,'directed',Y[0].mean(1),flush=True)
    def save(self,X,report):
        tag=report['tag']
        src=Path('runs/'+tag+'.npz')
        np.savez_compressed('runs/'+tag+'_part.npz',boxes=X)
        Path('runs/'+tag+'_part.npz').replace(src)
        report['output']=digest(X)
        Path('runs/'+tag+'.json').write_text(json.dumps(report,indent=1)+'\n')
    def load(self,tag):
        r=json.load(open('runs/'+tag+'.json'))
        X=np.load('runs/'+tag+'.npz')['boxes']
        assert digest(X)==r['output'] and r['inputs']['sha256']==self.info['sha256']
        self.check(X)
        return X

def run(tag='d5_gap0',depth='18',d='d5_domain',start='-',reps='3',shots='21',cap='60000',engine=Engine):
    tic=time.monotonic()
    h=engine(d)
    h.points()
    X=h.arr.copy() if start=='-' else h.load(start)
    report=h.init(tag,depth=int(depth),start=start,rounds=int(reps),shots=int(shots),cap=int(cap))
    for k in range(int(depth)+1):
        if k:
            X,pick=cut(X)
        Y,flags=h.contract(X,int(reps),int(shots))
        h.check(Y)
        box=edges(Y)
        rec=dict(k=k,before=len(X),after=len(Y),splits=unique(pick) if k else {},surround=box,
                 digest=digest(Y),kept=unique(flags),elapsed=time.monotonic()-tic)
        report['history'].append(rec)
        print(k,len(X),'->',len(Y),'r,c,v,z',np.round(np.array(box)[[0,1,3,4]].ravel(),6),rec['splits'],round(rec['elapsed'],1),flush=True)
        X=Y
        if len(X)>int(cap):break
    h.save(X,report)
if __name__=='__main__':run(*sys.argv[1:])
