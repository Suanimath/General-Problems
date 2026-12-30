"""Independent arbitrary-precision Cartesian ray trace. Uses the exact
binary quadrature, a common free sensor, fresh sines and cosines from pi.
Invokes no angular formulas from d5_polynomial.cpp.
"""
from d5_domain import *
from flint import arb, fmpq, ctx
import time,math
ctx.prec=164
def ar(a):
    v=Q(a)
    return arb(fmpq(v.numerator,v.denominator))
def encl(x):
    assert x.is_finite()
    l=math.nextafter(float(x.lower()),-math.inf)
    h=math.nextafter(float(x.upper()),math.inf)
    assert ar(l)<x and x<ar(h)
    return [l,h]
def physical(key,coords):
    a=report(key)
    c1,c2,_,t,*_=exact(a)
    n,m=[Q(u['refractive_indices_FdC'][1])for u in a['geometry']['elements']]
    H=1-(n-1)*t*c1/n
    u=(n-1)*(c2*H-c1)
    r,c,F,v=coords
    B=H/r
    g=(B-H)/u
    d=(u-(m-1)*c)/m
    x=(u+F)/(m-1)-c-d*v
    return [c1,c2,c/B,-x/B],[t,g,B*v/x,Q(0)],x/B
def trace(key,coords):
    cs,dists,scale=physical(key,coords)
    L=[row['refractive_indices_FdC']for row in report(key)['geometry']['elements']]
    ray,wave=pupil()[0],range(3)
    weights=list(map(ar,ray[:,2]))
    wt=3*sum(weights)
    rad=ar(6.25)
    origins=[(ar(a)*rad,ar(b)*rad) for a,b,_ in ray]
    C=list(map(ar,cs));T=list(map(ar,dists))
    a,b,c=arb(0),arb(0),arb(0)
    for field in range(3):
        th=arb.pi()*field/120
        sy,cz=th.sin(),th.cos()
        m0=m1=m2=m3=arb(0)
        for k in wave:
            n,s=ar(L[0][k]),ar(L[1][k])
            mats=[1/n,n,1/s,s]
            for (x,y),w in zip(origins,weights):
                l,p,h=arb(0),sy,cz
                for curv,dist,eta in zip(C,T,mats):
                    # Intersection with vertex-referenced spherical cap.
                    dot=h-curv*(l*x+p*y)
                    r2=x*x+y*y
                    inc=(dot*dot-curv*curv*r2).sqrt()
                    dl=curv*r2/(dot+inc)
                    X,Y,Z=x+l*dl,y+p*dl,h*dl
                    delta=(1-eta*eta*(1-inc*inc)).sqrt()-eta*inc
                    l,p,h=eta*l-delta*curv*X,eta*p-delta*curv*Y,eta*h+delta*(1-curv*Z)
                    shift=(dist-Z)/h
                    x,y=X+shift*l,Y+shift*p
                    assert h>0 and inc>0
                l,p=l/h,p/h
                m0+=w*x;m1+=w*y;m2+=w*l;m3+=w*p
                a+=w*(x*x+y*y);b+=w*(x*l+y*p);c+=w*(l*l+p*p)
        a-=(m0*m0+m1*m1)/wt
        b-=(m0*m2+m1*m3)/wt
        c-=(m2*m2+m3*m3)/wt
    assert c>0
    return (a-b*b/c)*2500/9,-b/c,ar(scale)
def verify(tag='d5_poly4',out='d5_cartesian',tests='0'):
    start=time.monotonic()
    spec=json.load(open('runs/'+tag+'.json'));key=spec['key']
    assert spec['sampling_step']==1
    center=list(map(Q,spec['center']));widths=list(map(Q,spec['extent']))
    rng=np.random.default_rng(81231);data=[]
    for k in range(1+int(tests)):
        y=[Q(0)]*4 if not k else list(map(Q,rng.integers(-8,9,4).tolist()))
        if k:
            y[2]=abs(y[2]); y=[u/Q(8) for u in y]
        coords=[t+u*w for t,u,w in zip(center,y,widths)]
        S,b,scale=trace(key,coords)
        psi=2048*scale*scale*(S-ar(spec['ceiling']))
        rho=max(map(abs,y))
        err=Q(spec['error'])*rho**(spec['degree']+1)
        lo,hi=-err,err
        for row,exps in zip(spec['enclosure'],spec['labels']):
            val=math.prod(u**e for u,e in zip(y,exps))
            l,h=map(Q,row)
            lo+=min(val*l,val*h);hi+=max(val*l,val*h)
        assert ar(lo)<psi and psi<ar(hi)
        result=dict(t=[float(u)for u in y],score=encl(S),sensor=encl(b),scale=encl(scale),objective=encl(psi),
            polynomial=[float(lo),float(hi)])
        print(k,result,flush=True)
        data.append(result)
    proof=dict(input=tag,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),key=key,center=spec['center'],
        precision=ctx.prec,rays=9216,ceiling=spec['ceiling'],tests=data,elapsed=time.monotonic()-start)
    Path('runs/'+out+'.json').write_text(json.dumps(proof,indent=1)+'\n')
if __name__=='__main__':verify(*sys.argv[1:])

