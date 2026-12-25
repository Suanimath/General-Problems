"""Bound the defining equations of the C18 polynomial surrogate on a norming mesh."""
from cone import constants,ptr,dyad,ct
from spectral import *
from time import perf_counter
from functools import lru_cache
from math import prod
lib=ct.CDLL(str(Path(__file__).with_name('libpoly.so')))
lib.verify_poly.argtypes=[ptr,ptr]+[ct.c_int]*6+[ptr]*3
lib.verify_poly.restype=ct.c_int
lib.verify_grid.argtypes=[ct.c_int]*5+[ptr,ptr,ct.c_int64]+[ptr]*8
lib.verify_grid.restype=ct.c_int

@lru_cache(maxsize=32)
def cosines(m):
    return [(A.pi()*k/m).cos() for k in range(2*m)]
def nearest(x,k):
    scale=1<<k
    y=x*scale
    n=min(scale,max(-scale,int((y.mid()+A(1)/2).floor().unique_fmpz())))
    must(abs(y-n)<=1,'cosine input accuracy')
    return n
def basis(n,m):
    # n,m are degrees, not lengths.
    raw=np.array([nearest(v,62) for v in cosines(m)],dtype=np.int64)
    return np.ascontiguousarray(raw[(np.outer(np.arange(m+1),np.arange(n+1)))%(2*m)])
def cc_weights(m):
    # Lobatto integral of r da for a=2r-1, i.e. of 2r dr. Degree m-1 in other factors.
    # Integral da of T_j(a) = 2/(1-j^2) for even j.
    cc=cosines(m)
    vals=[]
    for i in range(m+1):
        denom=2 if i in (0,m) else 1
        total=sum(A(2)*cc[(i*j)%(2*m)]/((1-j*j)*(2 if j in (0,m) else 1)) for j in range(0,m+1,2))
        vals.append(total*(1+cc[i])/(m*denom))
    must(1 in sum(vals),'CC sum')
    return np.array([dyad(v,55) for v in vals],dtype=np.int64)
def angular_weights(m):
    return np.array([dyad(A(1)/(m*(2 if j in (0,m) else 1)),55) for j in range(m+1)],dtype=np.int64)

def quantize(z):
    norms=abs(z).sum(axis=(1,2,3))
    exponents=np.floor(62-np.log2(norms)).astype(np.int64)
    exponents=np.clip(exponents,55,85)
    x=np.rint(np.ldexp(z,exponents[:,None,None,None]))
    must(np.isfinite(x).all() and abs(x).max()<=D(1<<62),'coefficients')
    arr=np.ascontiguousarray(x,dtype=np.int64)
    for k,v in enumerate(arr):
        if sum(map(abs,map(int,v.flat)))>(1<<62):
            exponents[k]-=1
            arr[k]=np.rint(np.ldexp(z[k],exponents[k]))
    return arr,exponents

def information(v):
    # Exact sums needed for the trigonometric second derivative enclosure.
    z=abs(v)
    mass=int(z.sum())
    a=[mass]
    for j in range(3):
        r=list(map(int,z.sum(axis=tuple(i for i in range(3) if i!=j))))
        a.extend([sum(k**d*t for k,t in enumerate(r)) for d in (1,2)])
    return a

def mesh(data,guard,j=0,total=1,ns=(21,34,36)):
    start=perf_counter()
    z=generate(data,ns)
    nr,nu,nt=ns
    ms=(3*nr,3*(nu+1),4*nt)
    m1,m2,m3=ms
    must(m1>=2*nr+1 and 2*m2>4*nu+2 and m3>=4*nt,'moment polynomial degrees')
    must(3*(2*nt+2)<=2*m3,'field grid')
    sizes=[n+1 for n in ns]
    lens=[m+1 for m in ms]
    must(prod(lens)*len(z)<2**31 and max(ns)<100,'native index range')
    tr=[basis(n,m) for n,m in zip(ns,ms)]
    inputs=[np.ascontiguousarray(h[:,1],dtype=np.int64) for h in tr]
    wr,wu=cc_weights(m1),angular_weights(m2)
    q,scales=quantize(z)
    # The named coordinates C, M, stop x, stop y must not depend on r.
    must(not q[[0,1,46,47],1:].any() and not q[1,0,1:].any(),'fixed coordinates')
    if not np.isfinite(z).all():raise ValueError('non-finite')
    vals=np.empty((len(z),prod(lens)),np.int64)
    for i,row in enumerate(q):
        code=lib.verify_poly(row,vals[i],*sizes,*lens,*tr)
        must(code==0,'tensor evaluation')
        if i%8==0:guard.tick(j,total)
    # In coefficient units each of three exact-basis replacements costs <=1.
    # The three integer roundings cost (A*B+A+1)/2.
    A0,B0,_=sizes
    e=(A0*B0+A0+2)//2+3
    pp=constants(data,55)
    ranges=np.zeros((120,2),np.int64)
    ranges[:,0]=(1<<63)-1
    ranges[:,1]=-ranges[:,0]
    moments=np.zeros((m3+1,3,2),np.int64)
    for lo in range(0,m1+1,8):
        code=lib.verify_grid(*lens,lo,min(lo+8,m1+1),vals,scales,e,*inputs,wr,wu,pp,ranges,moments)
        must(code==0,'residual sweep')
        guard.tick(j,total)
    must((ranges[:,1]>=ranges[:,0]).all() and (moments[:,:,1]>=moments[:,:,0]).all(),'ranges')
    return dict(name=data['name'],wave=data['wave'],x=data['x'],degree=ns,mesh=ms,scales=scales,
        rounding_units=e,coefficient_bounds=[information(v) for v in q],
        constants=pp,ranges=ranges,moments=moments,grid_scale=55,elapsed_s=perf_counter()-start),q

def main(pilot=False):
    out=FOLDER/('pilot' if pilot else 'mesh')
    guard=Guard(out)
    j=0
    for name in ('reference','protected'):
        for wave in range(3):
            key=f'{name}_{wave}'
            data,q=mesh(case(name,wave),guard,j,6)
            save(out/f'{key}.json',data)
            if pilot:np.savez_compressed(out/f'{key}.npz',q=q)
            z=np.array(data['ranges'])/(1<<55)
            print(key,'s',round(data['elapsed_s'],3),'residuals',abs(z[48:96]).max(),
                  'stop',abs(z[91:94]).max(),'field0',data['moments'][-1,:,:].mean(axis=1)/(1<<55),flush=True)
            j+=1
            guard.tick(j,6,True)
            if pilot:return
if __name__=='__main__':main('--pilot' in sys.argv)
