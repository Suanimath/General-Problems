"""Front-stop long-track chart for the negative-first air-spaced doublet.

Optical power is in inverse focal units. Thicknesses T, G, D are in
focal units. The two actual materials and the fixed 12.5 mm EPD never
change between generating a proposal and its real-ray test.
"""
from r2_extended import extend
extend()
from base import *
from pathlib import Path
from project import allpairs

SIN=np.sin(np.pi/60.)
F=100.99995

def construct(xp,n,m,q,r,mode,f=F):
    h,v,y,w=r.T
    C=1.+(n-1.)/SIN
    lo=n/C
    hi=1.+(n-1.)/n*(1.+xp.sqrt((n/SIN)**2-1.))
    if mode==0:a=lo*(hi/lo)**h
    if mode==1:a=1.+(hi-1.)*h*h
    if mode==2:a=.35+1.45*h
    if mode==3:a=1.+xp.where(h>.5,1.,-1.)*xp.exp(-10.*xp.abs(2.*h-1.)-.24)
    if mode==4:a=.40+.59*h
    if mode==5:a=lo*(1.+h*3.)
    if mode==6:a=.5+1.25*h
    if mode==7:a=.58+.26*h
    # P = -p*t1, bounded from above by exact chief-ray transmission.
    Pmax=C*a-n
    # E=(a-q*b) must exceed (a-1)^2/P on the first-order branch.
    span=(a*(1.-q)-(a-1.)**2/xp.maximum(1.e-10,Pmax))/q
    eta=xp.exp(-10.*v)
    if mode in (2,6):eta=.06+.90*v
    if mode==7:eta=xp.exp(-5.8+4.5*v)
    b=a+eta*span
    E=a-q*b
    lower=xp.maximum((a-1.)**2/xp.maximum(1.e-10,E),1.e-4)
    if mode in (1,5):y=1.-.6*y*y
    if mode in (2,6):y=.52+.47*y
    P=lower*(xp.maximum(Pmax,1.e-9)/lower)**y
    if mode==7:P=xp.exp(-.1+1.65*y)
    e=(a-1.)**2/P
    L=m/(q*a)*(b*(a-1.)/n+(b-a)*(a-e))
    high=b-L-60.0001/f
    D=2.0001/f+w*(high-2.0001/f)
    if mode in (0,2):D=2.0001/f+(1.-w*w)*(high-2.0001/f)
    if mode==3:D=2.0001/f+w*w*(high-2.0001/f)
    A=b-L-D
    u=q*(b+L+L*L/D)/(E-e)
    T=P/u;gap=(b-a)/u
    # e.g. v = -m*(b-A)/D in reduced-slope conventions.
    P1=n*(1.-a)/T
    P2=(-u-P1)/a
    P3=(m*(b-A)/D+u)/b
    P4=(1.-m*(b-A)/D)/A
    first=(P1+P2-T/n*P1*P2)
    rear=(P3+P4-D/m*P3*P4)
    c0=P1/(n-1.)/f;c1=P2/(1.-n)/f
    c2=P3/(m-1.)/f;c3=P4/(1.-m)/f
    z=xp.stack((100.*c0,100.*c1,100.*c2,f*T*.1,f*gap*.1,f*D*.1,
               xp.zeros_like(a),xp.full_like(a,.5),xp.full_like(a,f-100.)),1)
    # Geometry screens. Full caps and all three wavelengths follow in the
    # true ray model. These paraxial estimates are not exclusion proofs.
    h2=(b*T/n+gap)/a;h3=(A*h2+D/m)/b
    r1=xp.maximum(6.25,6.25*a+f*SIN*T/n)
    r2=xp.maximum(6.25*b+f*SIN*h2,6.25*A+f*SIN*h3)
    caps=xp.maximum(xp.maximum(abs(c0),abs(c1))*r1,xp.maximum(abs(c2),abs(c3))*r2)
    good=(xp.isfinite(z).all(axis=1)&(P<=Pmax)&(span>0.)&(E>e)&(A>60./f)&(T>2./f)
          &(D>2./f)&(gap>0.)&(u>0.)&(rear>0.)&(caps<1.12)&(abs(first+u)<1.e-9))
    slot=xp.where(c0>0.,10,0).astype(xp.int32)
    extra=xp.stack((a,b,A,P,T,gap,D,u,rear,c3,abs(1.+f*T*c1)*SIN,caps),1)
    return z,slot,extra,good

def check(n=10000):
    rng=np.random.default_rng(41969)
    pairs=allpairs()
    summaries=[]
    for mode in range(8):
        i=pairs[rng.integers(0,len(pairs),n)]
        m0,m1=N[i].T;q=V[i[:,0]]/V[i[:,1]]
        with np.errstate(all='ignore'):
            z,s,x,ok=construct(np,m0,m1,q,rng.random((len(i),4)),mode)
        m0=m0[ok];m1=m1[ok];q=q[ok];z=z[ok];x=x[ok];i=i[ok];s=s[ok]
        assert len(x)
        a,b,A,P,T,g,D,u,rear,c3,chief,caps=x.T
        U=(a-1.)**2/T
        axial=u*(a-q*b)-U-q*(A+(b-A)**2/D)
        lateral=b-A-D-m1/(q*a)*(b*(a-1.)/m0+(b-a)*(a-U/u))
        # Direct paraxial power and height, independently of the chart.
        h=np.ones_like(T);k=np.zeros_like(h)
        for c,d,l,r in zip([*z[:,:3].T*.01,c3],[*z[:,3:6].T*10.,0.],
                             (1.,m0,1.,m1),(m0,1.,m1,1.)):
            k-=(r-l)*c*h;h+=d*k/r
        err=np.max(np.abs(np.stack([axial,lateral,h-A,k*F+1.])),axis=1)
        assert err.max()<1.e-8 and chief.max()<=1.+1.e-12
        summary=dict(mode=mode,samples=n,count=len(x),err=err.tolist(),max_chief=chief.max(),
                     long_T_mm=T.max()*F,long_G_mm=g.max()*F,long_D_mm=D.max()*F,
                     min_abs_front_power_per_mm=u.min()/F,min_rear_power_per_mm=rear.min()/F,
                     meniscus=int(np.sum((z[:,0]*z[:,1]>0.)&(z[:,2]*c3>0.))))
        summaries.append(summary)
        print(mode,len(x),'err',err.max(),'track',round(F*(T+g+D+A).max(),1),'min u',u.min())
    Path('runs/far_chart_check.json').write_text(json.dumps(summaries,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':check(*map(int,sys.argv[1:]))
