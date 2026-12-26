"""Chargeable optical constraints for the meridional boundary of the real stop.
Keep the nominal clear-aperture test. The larger footprint determines the sag.
"""
from fast_dg import *
from fast_dg import _I,_P
BUNDLE.meridional_stop.argtypes=[_I,_P,_P,_P]
BUNDLE.meridional_stop.restype=_I
def rim(z,grad=False,bill=None):
    z=np.ascontiguousarray(z,dtype=np.float64)
    require(z.shape==(37,),'37 optical coordinates')
    e=np.empty((11,38 if grad else 1))
    costs=np.zeros(2,np.int32)
    err=BUNDLE.meridional_stop(int(grad),z.ctypes.data,e.ctypes.data,costs.ctypes.data)
    if bill is not None:
        # Charge all 15 slots including aborted attempts. Count each partial
        # secant trace as an individual forward call and a full ray.
        bill['attempts']+=1
        bill['value_calls']+=int(costs[0])+int(not grad)
        bill['jac_calls']+=int(grad)
        bill['value_rays']+=int(costs[0])+15*int(not grad)
        bill['jac_rays']+=15*int(grad)
    if err:raise ArithmeticError('mechanical rim '+str(err))
    require(costs[1]==15 and costs[0]<=126 and np.isfinite(e).all(),'aim accounting')
    return e

def empty_charge():
    return dict(attempts=0,value_calls=0,jac_calls=0,value_rays=0,jac_rays=0)

class Aiming:
    def __init__(self,L,*args,**kwargs):
        super().__init__(L,*args,**kwargs)
        self.L=L
        if not hasattr(L,'stop_bill'):L.stop_bill=empty_charge()
    def aperture(self,z,grad,probe):
        if not getattr(self.L,'real_stop',True):return None
        return rim(z,grad,self.L.stop_bill)*getattr(self.L,'rim_buffer',1.)

class Mechanical(Aiming,Bundle):
    pass

