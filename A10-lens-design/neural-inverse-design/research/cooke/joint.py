"""C16. Positive shared disk / rim formulas in (s=x^2+y^2,y).

Rows are x>=0, y, disk-average weight, rim-average weight.  Each real ray
represents its x mirror, not its y mirror.  JOINT.md gives the proof.
"""
import numpy as np
from functools import lru_cache
from common import BASE,read

def closed(d,exact=False):
    import math
    if exact:
        import sympy as sp
        q=sp.Rational
        sqrt=sp.sqrt
    else:
        q=lambda a,b:a/b
        sqrt=math.sqrt
    grid=[]
    def add(s,t,m,w=0):
        if t==0:grid.append([sqrt(s),0,m,w])
        else:
            for sign in (-1,1):
                grid.append([sqrt(s-t),sign*sqrt(t),m/2,w/2])
    if d==3:
        add(0,0,q(1,6))
        add(q(1,2),q(1,4),q(2,3))
        add(1,q(1,2),q(1,6),q(1,1))
    elif d==5:
        a=(sqrt(17)-1)/20
        for c,alpha,u in ((q(1,3),-2*a,0),(q(2,3),a,q(3,4))):
            gap=sqrt(alpha**2+q(1,5))
            rim=c/2
            for sign in (-1,1):
                s=q(1,2)+(alpha+sign*gap)/2
                beta=(1-sign*alpha/gap)/2
                z=c*beta/(6*s*(1-s))
                rim-=z*s
                add(s,s*u,z)
            add(1,u,rim,c)
    else:raise ValueError('closed form available for degrees 3 and 5')
    return grid if exact else np.array(grid,dtype=float)

@lru_cache(maxsize=10)
def joint(d):
    if d in (3,5):return closed(d)
    if d in (7,9):
        return np.array(read(BASE/f'data/C16/d{d:02}.json')['grid'],float)
    raise ValueError('unsupported degree')

def separate(radial,angular=None,rim=None):
    from disk import product
    main=product(radial,angular or radial)
    nr=rim or angular or radial
    t=np.pi*(np.arange(nr)+.5)/nr
    return np.vstack((np.c_[main,np.zeros(len(main))],
                      np.c_[np.sin(t),np.cos(t),np.zeros(nr),np.full(nr,1./nr)]))

def error(grid,d):
    from disk import asfloat,disk
    from math import comb
    x,y,w,b=grid.T
    s=x*x+y*y
    volume=max(abs(w@(s**i*y**j)-asfloat(disk(i,j)))
               for j in range(d+1) for i in range(d+1-j))
    boundary=max(abs(b@(y**j)-(0 if j%2 else comb(j,j//2)/2**j)) for j in range(d+1))
    return volume,boundary
