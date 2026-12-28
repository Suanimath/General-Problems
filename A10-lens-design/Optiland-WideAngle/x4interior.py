"""Detect extrema of the clear aperture inside the physical pupil."""
from x4face import *
from optical import get

def disk(key):
    s,j,R=get(key,False)
    # Search transverse and radial directions at the highest field where a
    # nearly grazing re-fraction can shift a peak away from the marginal ray.
    h,_=rimcheck(s,j,R,N=121,az=360)
    ext=np.zeros(16)
    yz=np.linspace(0.,1.,6001)
    P=np.column_stack([np.zeros(len(yz)),yz])
    for field in [30.,29.5,29.,28.,26.]:
        for w in range(3):
            beam(s,j,R,field,w,P,ext)
    h2=np.maximum(h,np.sqrt(ext))
    delta=h2-h
    eps=1.02e-4+.9e-5*h2;eps+=np.where(delta>0.,.001,0.)
    ap=h2+eps;ap[j]=R
    print(key,'miss',[(i,round(v,6))for i,v in enumerate(delta)if v>1.e-5],'check',analyze(s,j,R,ap),flush=True)
if __name__=='__main__':
    for k in sys.argv[1:]:
        try:disk(k)
        except (AssertionError,ValueError,ArithmeticError)as e:print('error',k,type(e),str(e)[:67],flush=True)

