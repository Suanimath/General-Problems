"""Sample zero-stable recurrences with prescribed DC and Nyquist moments."""
import argparse
import numpy as np
import json


def coefficients(A,p):
    """For s taps fit order p at +1 and a zero of multiplicity s-p at -1."""
    s=A.shape[-1]
    j=np.arange(s)
    rows=[(q+1)*(-j)**q for q in range(p)]
    rows+=[(-1)**j*(-j)**q for q in range(s-p)]
    target=1.-A@np.stack([(-j)**q for q in range(1,p+1)],axis=1)
    return target@np.linalg.inv(np.array(rows,dtype=float))[:,:p].T


def parameters(x,s,linear):
    """Zero stability by construction. x is a batch of damped real/complex roots."""
    d=len(x)
    P=np.tile([1.,-1.],(d,1))
    for i in range(linear):
        P=np.pad(P,((0,0),(0,1)))-x[:,i,None]*np.pad(P,((0,0),(1,0)))
    for i in range(linear,s-1,2):
        r=x[:,i,None]; v=x[:,i+1,None]*r
        P=(np.pad(P,((0,0),(0,2)))-2*v*np.pad(P,((0,0),(1,1)))
               +r*r*np.pad(P,((0,0),(2,0))))
    return -P[:,1:]


def sample(s,p,linear,count,seed):
    rng=np.random.default_rng(seed)
    theta=np.linspace(0.,np.pi,129)[1:-1]
    z=np.exp(1j*theta)
    t=z[None]**-np.arange(s)[:,None]
    best=[]
    for j in range(count):
        batch=4096
        x=rng.uniform(-.95,.95,(batch,s-1))
        a=parameters(x,s,linear)
        b=coefficients(a,p)
        # Necessary screen on phase and gain at half of the targeted band.
        r=(z[None]-a@t)/(b@t)
        q=r.real
        crossing=(q[:,:-1]*q[:,1:]<=0)
        radius=np.abs(r[:,:-1])
        edge=np.min(np.where(crossing,radius,20.),axis=1)
        error=np.abs(r[:,14]-1j*theta[14])
        val=np.where((q[:,1]>0)&(q[:,6]>0)&crossing.any(axis=1),
                  edge-.8*error-.001*np.sum(b*b,axis=1),-10.)
        for k in np.argsort(val)[-4:]:
            best.append(dict(A=a[k].tolist(),B=b[k].tolist(),r=float(edge[k]),
                      err=float(error[k]),x=x[k].tolist(),score=float(val[k])))
    return sorted(best,key=lambda y:-y["score"])[:4]


def cases(n):
    for s,p in ((4,3),(5,3),(6,3),(6,4),(7,4),(8,4),(9,4),(8,5),(9,5),(10,5),(11,5)):
        for j in range(s%2==0,min(5,s),2):
            a=sample(s,p,int(j),n,122605+s*100+p*10+j)
            yield dict(s=s,p=p,real=int(j),top=a)
            b=a[0]
            print(s,p,j,round(b["r"],4),round(b["err"],5),round(b["score"],6),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--count",type=int,default=3)
    parser.add_argument("--out",required=True)
    args=parser.parse_args()
    with open(args.out,"w") as f:
        json.dump(list(cases(args.count)),f,indent=2)
