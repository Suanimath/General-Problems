"""Optiland 3e public inputs and physical constraints. Lengths are millimetres."""
from pathlib import Path
import numpy as np
from common import Guard as ParentGuard,read,save
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
VERSION='0.7.1'
URL='https://optiland.readthedocs.io/en/stable/examples/Tutorial_3e_Glass_Expert_Categorical_Optimization.html'
WAVES=(.4861,.5876,.6563)
CURVED=np.array([0,1,2,4,6,8,9,10],dtype=int)
MEDIA=np.array([0,2,3,6,7,9],dtype=int)
START_G=['N-BK7']*6
ORIGIN=np.array([1000.,1000.,1000.,1000.,-1000.,-1000.,1000.,-1000.,
                 25.,5.,25.,25.,25.,25.,25.,25.,5.,25.,200.])
PAPER_G=['S-PHM53','BSL21','TIH14','S-FPL52','LAH59','N-SF56']
PAPER=np.array([48.0692,164.247,372.861,228.955,-387.184,-405.699,406.228,-435.409,
                13.736,.442024,15.5605,9.89194,10.0433,10.0471,8.84993,13.7508,.446604,17.1103,35.6867])
TLO=np.array([8.,.4,8.,3.,10.,10.,3.,8.,.4,6.,20.])
THI=np.array([20.,5.,20.,10.,20.,20.,20.,20.,5.,20.,45.])
# Unlike the stop labels, the two height operands of the public problem use exactly .714.
BASE_SPEC=(100.,5.,14.)
def angles(spec=BASE_SPEC):
    return np.array([-1.,-5./7.,0.,5./7.,1.])*spec[2]
def chief():
    return np.array([-1.,-.714,0.,.714,1.])
def inside(q,tol=0.):
    q=np.asarray(q)
    return bool(q.shape==(19,) and np.isfinite(q).all() and (abs(q[:8])>0).all() and
                (abs(q[:8])<=500.+tol).all() and (q[8:]>=TLO-tol).all() and (q[8:]<=THI+tol).all())
def require(ok,msg):
    if not ok:raise ArithmeticError(msg)
class Guard(ParentGuard):
    def tick(self,i,total,force=False):
        if (ROOT/'STOP').exists():raise SystemExit('paused by joint_design/STOP')
        super().tick(i,total,force)
def grid():
    u=np.linspace(-1.,1.,16)
    xx,yy=np.meshgrid(u,u)
    ok=(xx*xx+yy*yy<=1.)
    return np.column_stack((xx[ok],yy[ok]))
def catalog():
    return read(DATA/'J00/catalog.json')['records']
def indices(glasses,records=None):
    records=catalog() if records is None else records
    return np.array([records[g]['n'] for g in glasses]).T
