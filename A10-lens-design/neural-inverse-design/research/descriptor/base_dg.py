"""Double-Gauss DG benchmark, CPU-only. All lengths in mm."""
from pathlib import Path
from functools import lru_cache
from time import perf_counter,process_time
import numpy as np
import os
from common import Guard as ParentGuard,read,save
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
UPSTREAM='9cf0d2594c870baa43856a856d46bbc146c2ce12'
PAPER_F=95.5
CODE_F=99.5
EPD=33.33
FOV=14.
FIXED=np.array([14.2530593,12.4281291])
# z = [10 x 100*curvature, 8 thicknesses, image distance, nD[6], nC[6], nF[6]]
CURVED=np.array([0,1,2,3,4,6,7,8,9,10])
THICK=np.array([0,1,2,3,6,7,8,9])
GLASS=np.array([0,2,3,6,7,9])
CNAMES=['rms2','dropped_x10','edge','axis','working','efl']
def require(value,message):
    if not value:raise ArithmeticError(message)
class Guard(ParentGuard):
    def tick(self,i,total,force=False):
        if (ROOT/'STOP').is_file():raise SystemExit('STOP')
        super().tick(i,total,force)
def theta(q,ids):return np.r_[q,ids]
def radii(z):
    return np.divide(100.,z[:10],out=np.full(10,np.inf),where=z[:10]!=0.)
def thickness(z):
    return np.r_[z[10:14],FIXED,z[14:19]]
def full_indices(z):
    n=np.ones((3,11))
    n[:,GLASS]=z[19:].reshape(3,6)
    return n
def pack(q,g):
    tr=np.array(q,dtype=float)
    return np.r_[100./tr[:10],tr[10:18],tr[18] if len(tr)>18 else 0.,np.array(g).T.ravel()]
def unpack(z,free):
    return np.r_[radii(z),z[10:19 if free else 18]]
def metadata():return read(DATA/'DG00/input.json')
@lru_cache(maxsize=1)
def catalog():
    m=metadata()
    return np.array(m['indices']),m['names']
def inside(q,tol=0.):
    q=np.array(q)
    a=np.array([20.,50.,20.,20.,20.,20.,50.,20.])
    return bool(len(q) in (18,19) and np.all(np.isfinite(q)) and q[0]>0. and
           (abs(q[:10])>=4.-tol).all() and (abs(q[:10])<=1000.+tol).all() and
           (q[10:18]>=.1-tol).all() and (q[10:18]<=a+tol).all())

