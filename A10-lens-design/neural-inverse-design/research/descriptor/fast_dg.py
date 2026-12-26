"""DG26. Evaluate an entire rule in one compiled call. See check_fast.py."""
from base_dg import *
import ctypes as ct
BUNDLE=ct.CDLL(str(ROOT/'libbundle.so'))
_P=ct.c_void_p
_I=ct.c_int
BUNDLE.dg_bundle.argtypes=[_I,_P,_P,_P,_I,_P,_P,_P,_P,_I,_I,_P,_P,_P]
BUNDLE.dg_bundle.restype=_I
BUNDLE.dg_bundle_extra.argtypes=[*BUNDLE.dg_bundle.argtypes,_P]
BUNDLE.dg_bundle_extra.restype=_I
@lru_cache(maxsize=60)
def parts(e):
    small=np.ascontiguousarray(e.small,dtype=np.int32)
    idx=np.ascontiguousarray(e.idx,dtype=np.int32)
    rays=np.ascontiguousarray(e.bun,dtype=np.float64)
    w=np.ascontiguousarray(e.weights,dtype=np.float64)
    sq=np.ascontiguousarray(e.sq.ravel(),dtype=np.float64)
    test=np.ascontiguousarray(rays[small])
    require(not e.full and e.epd==EPD and rays.shape==(len(rays),5) and e.main<=len(rays)
            and w.shape==sq.shape==idx.shape==(e.main-3,) and small.shape==(10,)
            and min(idx)>=0 and max(idx)<=2 and min(small)>=0 and max(small)<len(rays),'trained pupil only')
    return rays,w,sq,idx,small,test,np.arange(10,dtype=np.int32)
class Bundle:
    def __init__(self,L,e,pivot,sign):
        self.rays,self.w,self.sq,self.idx,self.pick,self.test,self.ten=parts(e)
        self.e=e
        m=L.shop if getattr(L,'shop',None) else (0.,0.,0.)
        self.nc=12+20*int(L.cyl)+6*bool(m[0])+4*bool(m[2])
        self.ns=42+6*(L.beta>0.)
        lat=getattr(L,'lat',0.)
        self.nr=(e.main-3)*6*(1+(L.beta>0.))+6*(lat>0.)
        theta=L.f*np.tan(np.deg2rad([9.8,14.]))
        self.p=np.array([L.margin,L.buff,sign,*m,pivot,L.cyl,L.beta,lat,*theta,self.nc],float)
        require(self.p.shape==(13,) and 0<=pivot<10,'configuration')
    def aperture(self,z,grad,probe):return None
    def work(self,z,grad=False,pencil=False,probe=False):
        require(z.shape==(37,) and z.dtype==np.float64 and z.flags.c_contiguous,'state')
        ray=self.test if probe else self.rays
        c=38 if grad else 1
        y=np.empty((0 if probe else self.nr,c))
        h=np.empty((self.nc,c))
        v=np.empty((self.ns,c))
        pick=self.ten.ctypes.data if probe else self.pick.ctypes.data if pencil else None
        extra=self.aperture(z,grad,probe)
        args=(int(grad),z.ctypes.data,self.p.ctypes.data,ray.ctypes.data,len(ray),
             self.w.ctypes.data,self.sq.ctypes.data,self.idx.ctypes.data,pick,0 if probe else self.e.main,len(y),
             y.ctypes.data,h.ctypes.data,v.ctypes.data)
        if extra is None:status=BUNDLE.dg_bundle(*args)
        else:
            require(extra.shape==(11,c) and extra.dtype==np.float64 and extra.flags.c_contiguous,'cover')
            status=BUNDLE.dg_bundle_extra(*args,extra.ctypes.data)
        if status:raise ArithmeticError('compiled ray '+str(status))
        return y,h[:,0],h[:,1:],v if probe or pencil else None
    def probe(self,z):
        _,h,_,v=self.work(z,probe=True)
        return v[:,0],h

