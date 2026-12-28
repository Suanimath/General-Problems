"""Compact two-colour chart following the sign and power inequalities.

All bounds here are for the normal domain specified in FAR.md. A shifted
subset of its interior is evaluated; this is not interval branch-and-bound.
"""
from far_exact import *

def map_box(xp,g,s,mode):
    nf,nd,nc=g[:,0].T;mf,md,mc=g[:,1].T
    d1=(nc-1.)/(nf-nc);d2=(mc-1.)/(mf-mc);q=d1/d2
    h,y,w,l,j,k=s.T
    delta=1./(d1*nf)
    hi=1.+(nc-1.)/nc*(1.+xp.sqrt((nc/SIN)**2-1.))
    low=nc/(1.+(nc-1.)/SIN)
    if mode==0:a=low*(hi/low)**h
    elif mode==1:a=.46+.44*h
    elif mode==2:a=.40+1.0*h
    elif mode==3:a=1.+(hi-1.)*h*h
    elif mode==4:a=.4+.56*h
    elif mode==5:a=.54+.36*h
    elif mode==6:a=1.-xp.exp(-.33-7.*h)
    elif mode==7:a=.50+.69*h
    else:raise ValueError('mode')
    af=a+delta*(a-1.)
    pmax=a*(1.+(nc-1.)/SIN)-nc
    emin=(a-1.)*(af-1.)/pmax
    hmax=(af*(1.-q)-emin)/q
    frac=xp.exp(-10.*y)
    if mode in (2,7):frac=.08+.87*y
    if mode in (1,5):frac=xp.exp(-5.6+4.*y)
    bf=af+frac*hmax
    emax=af-q*bf
    rho=xp.maximum(1.e-14,emin/emax)
    e=emax*rho**w
    if mode in (1,5):
        T=xp.exp(.05+1.57*w)
        e=(a-1.)*(af-1.)/T
    P=(a-1.)*(af-1.)/e
    b=a+(bf-af)*a/(af+(af-e)/d1)
    R=1.+(j-.5)*.00055
    k=1.+(k-.5)*.00245
    if mode in (1,5,7):
        R=1.+(j-.43)*.000077
        k=1.+(.54+(k-1.)/.00245)*.000485
    if mode==4:
        R=1.+(j-.5)*.002
        k=1.+.9*(k-1.)
    kappa=mf*d2;lam=1.+d2*(1.-k)
    B=b-kappa*(R*bf-b)
    upper=(B-.58)/lam
    D=.019+(upper-.019)*l
    if mode in (1,5):D=.19+l*.46
    if mode==6:D=upper*(.5+.50*l)
    point=xp.stack((a,b,P,D,R,k),1)
    z,slot,extra,keep=inverse(xp,g,point)
    keep=keep&(e>emin)&(e<emax)&(b>a)&(D>0.)&(q<1.)&(af>0.)&(P<pmax)
    return z,slot,extra,keep,point

def menu(mode):
    pair=allpairs()
    if mode in (0,2,3,4):return pair
    i,j=pair.T
    nd=N[i];md=N[j];q=V[i]/V[j]
    normal=(q>.42)&(q<.82)&(V[j]>57.)&(nd<1.91)&(md>1.42)
    # Anomalous first glasses, matched partial dispersion and a control.
    if mode==1:
        mask=normal&(S[j]-S[i]<.005)
    elif mode==5:
        mask=normal&(S[j]-S[i]<.0035)&(abs(nd-1.65)<.18)
    elif mode==6:
        mask=(q<.64)&(V[j]>64.)&(S[j]-S[i]<.013)
    elif mode==7:
        mask=(q<.74)&(V[j]>49.)&(S[j]-S[i]<.011)
    return pair[mask]

def validate(n):
    rng=np.random.default_rng(42812);out=[]
    for mode in range(8):
        P=menu(mode);i=P[rng.integers(len(P),size=n)];r=rng.random((n,6))
        with np.errstate(all='ignore'):
            z,slot,extra,keep,x=map_box(np,G[i],r,mode)
            ref=forward(np,z[keep],G[i[keep]])
        err=abs(x[keep]-ref)/(1.+abs(x[keep]))
        assert err.max()<1.e-8
        log=dict(mode=mode,catalogue=len(P),tested=n,projected=len(ref),max_error=float(err.max()),
                 r_min=list(map(float,np.min(x[keep],axis=0))),r_max=list(map(float,np.max(x[keep],axis=0))))
        print(mode,len(P),len(ref),err.max())
        out.append(log)
    Path('runs/far_box_check.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':validate(int(sys.argv[1]))
