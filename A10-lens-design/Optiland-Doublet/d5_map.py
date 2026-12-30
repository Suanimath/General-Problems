"""Reference implementation for the projective inverse and its residual checks."""
from d5_inverse import *
from d4_native import load,names,G,V,trace,unique
import sys

def encode(l,i):
    n,m=G[i,1];q=V[i[0]]/V[i[1]];f=100+l[-1]
    E,g,U=l[3:6]*10/f/[n,1,m]
    x=l[0]*(1-n)*f/100;a=1+x*E
    y=x+l[1]*(n-1)*a*f/100;b=a+g*y
    z=y-l[2]*(m-1)*b*f/100;A=b+U*z
    return n,m,q,x,y,z,E,g,U

def decode(args,f):
    n,m,q,x,y,z,E,g,U=args
    t,(L,P),c,(a,b,A)=forward(*args)
    return np.r_[np.array(c[:3])*100/f,np.array([E*n,g,U*m])*f/10,0.,.5,f-100]

def polynomials(n,m,q,x,y,t):
    D=np.array([coeff(n,m,q,x,y,z,*t)[:4] for z in (-1.,0.,1.)])
    d0,d1,e0,e1=np.array([D[1],(D[2]-D[0])*.5,.5*(D[2]+D[0])-D[1]]).T
    return np.convolve(d0,e1)-np.convolve(d1,e0)

def solutions(n,m,q,x,y,t,f=100.999998):
    c=polynomials(n,m,q,x,y,t)
    with np.errstate(all='ignore'):
        for r in np.polynomial.polynomial.polyroots(c):
            if abs(r.imag)>1.e-7:continue
            z=r.real
            for k in range(2):
                a0=phi(n,m,q,x,y,z,*t);s=phi(n,m,q,x,y,z+1.e-21j,*t).imag*1.e21
                if s==0:break
                z-=a0/s
            base=(n,m,q,x,y,z)
            try:
                L=restore(*base,*t)
                if not np.isfinite(L).all(): continue
                tt,(A,P),C,H=forward(*base,*L)
                err=max(abs(np.subtract(tt,t)))
                if not err<1.e-6: continue
                X=decode((*base,*L),f)
            except (ZeroDivisionError,FloatingPointError):continue
            yield z,L,H,(A,P),X,err

def verify(dst='d5_map'):
    records=[]
    for file in sorted(Path('models').glob('*.json')):
        if '.' in file.stem:continue
        try:l,i,s=load(file.stem)
        except (KeyError,ValueError):continue
        if s not in (0,1,2,3,4,10,11) or l.shape!=(9,):continue
        n,m,q,x,y,z,E,g,U=args=encode(l,i)
        if g<0.:continue
        t=forward(*args)[0]
        candidates=list(solutions(n,m,q,x,y,t,100+l[-1]))
        if not candidates:raise RuntimeError(file)
        loss=[np.linalg.norm(v[4][:6]-l[:6]) for v in candidates]
        j=np.argmin(loss)
        records.append(dict(key=file.stem,slot=int(s),count=len(loss),error=float(loss[j]),idx=int(j),
                     slope=[x,y,z],target=t,roots=[(r,L,H,b,err) for r,L,H,b,u,err in candidates]))
    print('lenses',len(records),'worst',max(records,key=lambda x:x['error'])['key'],max(r['error'] for r in records),
         'multiplicity',np.bincount([r['count'] for r in records]))
    exact_n=exact()
    deg=symbolic()
    Path('runs/'+dst+'.json').write_text(json.dumps(dict(exact=exact_n,degrees=deg,fixtures=records),indent=1)+'\n')
    assert max(r['error'] for r in records)<1.e-5
def show(key):
    l,i,s=load(key)
    n,m,q,x,y,z,E,g,U=args=encode(l,i)
    t=forward(*args)[0]
    print(key,'inputs',n,m,q,x,y,z,t)
    for m0 in (1.,.5,0.):
        print('fraction',m0)
        for root,L,H,b,Vv,e in solutions(n,m,q,x,y,np.multiply(t,m0)):
            print(round(root,6),np.round(L,5),np.round(H,4),np.round(b,6),e)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
