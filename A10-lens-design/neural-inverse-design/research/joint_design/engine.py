"""J02 independent ray map and exact-residual representation of the 3e score."""
from shared import *
import ctypes as ct
from functools import lru_cache
from time import perf_counter
lib=ct.CDLL(str(ROOT/'libjoint.so'))
array=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
lib.six_trace.argtypes=[array,ct.c_double,array,ct.c_int,ct.c_int,array,array,ct.c_void_p]
lib.six_trace.restype=ct.c_int
def pack(q,n):
    q=np.array(q,dtype=float)
    return np.r_[100./q[:8],q[8:],n]
def unpack(x):
    return np.r_[100./x[:8],x[8:19]]
def parameters(x):
    n=np.ones(11);n[MEDIA]=x[19:]
    c=np.zeros(11);c[CURVED]=x[:8]/100.
    return c,x[8:19],n
def rows(h,p):
    # Column order is x_p, y_p, sin(angle), cos(angle), tan(angle).
    h=np.deg2rad(np.asarray(h,float))
    z=np.outer(np.ones(len(p)),h).T.ravel()
    return np.ascontiguousarray(np.column_stack((np.tile(p,(len(h),1)),np.sin(z),np.cos(z),np.tan(z))))
def trace(x,bundle,fn=5.,grad=True,wave=None):
    x=np.ascontiguousarray(x,dtype=float)
    require(x.shape==(25,) and bundle.ndim==2 and bundle.shape[1]==5,'shape')
    if wave is not None:
        wave=np.ascontiguousarray(wave,dtype=float)
        require(wave.shape==(6,),'spectrum')
    width=28 if wave is not None and grad else 26
    info=np.empty(106+width*11)
    out=np.empty((len(bundle),2,width if grad else 1))
    code=lib.six_trace(x,fn,bundle,len(bundle),int(grad),out,info,None if wave is None else wave.ctypes.data)
    if code:raise ArithmeticError(f'ray event {code}')
    if not np.isfinite(out).all():raise ArithmeticError('nonfinite trace')
    return out,info

class Rule:
    """Unitary compression of the two field reflections and the on-axis rings."""
    def __init__(self,spec=BASE_SPEC):
        self.spec=spec
        u=grid()
        v=u[u[:,0]>0.]
        self.n=len(u)
        require(len(v)*2==self.n==172,'uniform grid')
        keys,counts=np.unique(np.rint(np.sum(u*u,axis=1)*225).astype(int),return_counts=True)
        ax=np.column_stack([np.sqrt(keys/225.),np.zeros(len(keys))])
        self.n0=len(ax)
        self.k=len(v)
        self.wa=10.*np.sqrt(counts/self.n)
        # Two nonzero fields have opposite partners, and the x-mirror is free.
        self.wo=20./np.sqrt(self.n)
        self.targets=spec[0]*np.tan(np.deg2rad(angles(spec)[3:]))
        self.bundle=np.vstack([rows(chief()[3:]*spec[2],np.zeros((1,2))),
          rows([0.],ax),rows(angles(spec)[3:],v)])
        self.trace_size=len(self.bundle)
        self.residuals=2+self.n0+4*self.k

    def residual(self,Y):
        u=Y.shape[-1]
        e=Y[2+self.n0:].reshape(2,self.k,2,u).copy()
        e[:,:,1]-=e[:,:,1].mean(axis=1,keepdims=True)
        e*=self.wo
        y=Y[:2,1,:]*np.sqrt(2.)
        y[:,0]-=self.targets*np.sqrt(2.)
        a=Y[2:2+self.n0,0]*self.wa[:,None]
        return np.vstack((y,a,e.reshape(-1,u)))
    def evaluate(self,x,jac=False):
        y,diag=trace(x,self.bundle,self.spec[1],jac)
        a=self.residual(y)
        return a[:,0],a[:,1:] if jac else None,diag

    def channels(self,r):
        a=r[2:2+self.n0]
        b=r[2+self.n0:].reshape(2,-1)
        v=np.r_[a@a,(b*b).sum(axis=1)/2]
        return dict(chief_mm=r[:2]/np.sqrt(2.),rms_um=100.*np.sqrt(v),J=r@r)

def full(x,spec=BASE_SPEC,jac=False):
    g=grid()
    b=np.vstack([rows(chief()*spec[2],np.zeros((1,2))),rows(angles(spec),g)])
    Y,info=trace(x,b,spec[1],jac)
    y=Y[:5,1].copy()
    y[:,0]-=spec[0]*np.tan(np.deg2rad(angles(spec)))
    P=Y[5:].reshape(5,len(g),2,-1)
    E=P-P.mean(axis=1,keepdims=True)
    R=np.vstack((y,E.reshape(-1,Y.shape[-1])*10./np.sqrt(len(g))))
    rms=1000*np.sqrt(np.mean(np.sum(E[:,:,:,0]**2,axis=2),axis=1))
    return dict(J=R[:,0]@R[:,0],xy=P[:,:,:,0],rms_um=rms,chief=y[:,0],
             efl=info[0],epl=info[26],bfl=info[52],epd=abs(info[0])/spec[1],
             min_forward=info[104],min_cos=info[105],radii=info[106::26],res=R,info=info)

def compare(label,row):
    x=pack(row['q'],row['n'][1])
    spec=tuple(row['spec'])
    a=full(x,spec,True)
    e=Rule(spec)
    r,D,b=e.evaluate(x,True)
    z=a['res'][:,0];A=a['res'][:,1:]
    fro=lambda x,y:np.linalg.norm(x-y)/max(1.e-15,np.linalg.norm(x))
    result=dict(label=label,Jref=row['J'],J=a['J'],relative_J=abs(a['J']/row['J']-1.),
         xy=np.max(abs(a['xy']-row['xy'])),radius=np.max(abs(a['rms_um']-row['rms_um'])),
         para=max(abs(a[k]-row[k]) for k in ('efl','epl','epd')),
         reflected=abs(r@r/a['J']-1.),g=fro(A.T@z,D.T@r),gn=fro(A.T@A,D.T@D),steps=a['min_forward'])
    # Five-point differentiation across all powers, thicknesses and glass indices.
    step=np.r_[np.full(8,1.e-5),np.full(11,5.e-3),np.full(6,2.e-6)]
    def fun(w):return e.evaluate(w,False)[0]
    E=np.column_stack([(fun(x-2*s)-8.*fun(x-s)+8.*fun(x+s)-fun(x+2*s))/(12.*h)
          for s,h in zip(np.diag(step),step)])
    result['fd_rel']=np.max(np.linalg.norm(D-E,axis=0)/np.maximum(np.linalg.norm(D,axis=0),1.e-9))
    result['fd_all']=fro(D,E)
    return result

def run():
    root=DATA/'J02'
    guard=Guard(root)
    e=Rule()
    print('bundle',e.n0,e.trace_size,e.residuals)
    t=perf_counter();records=[]
    for j,k in enumerate(('reference','start')):
        row=read(DATA/f'J00/{k}.json')
        v=compare(k,row)
        print(v,flush=True)
        records.append(v)
        guard.tick(j+1,3)
    save(root/'engine.json',dict(**guard.metadata,bundle=e.trace_size,records=records,seconds=perf_counter()-t))
    for a in records:
        require(max(a[k] for k in ('xy','relative_J','radius','para','fd_rel','g','gn','reflected'))<1.e-6,'cross-check')
    guard.tick(3,3,True)
if __name__=='__main__':run()
