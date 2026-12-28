"""An exact two-colour chart in stop-normalized front-group coordinates.

Construct both powers and both group thicknesses from the stationary
heights at C and the actual ratios A_C/A_F, B_C/B_F. Works even when
the power is small. A and B are the paraxial output height and BFL.
"""
from fractions import Fraction as Q
from math import isqrt
from far_chart import *

def invert(n,m,a,b,P,D,R,k):
    # Normalize lengths to the C-line focal length. These are scalar
    # operations suitable for Fraction, numpy arrays or CUDA arrays.
    nf,nd,nc=n;mf,md,mc=m
    d1=(nc-1)/(nf-nc);d2=(mc-1)/(mf-mc);q=d1/d2
    af=a+(a-1)/(d1*nf)
    e=(af-1)*(a-1)/P
    bf=b*af/a+(b-a)*(af-e)/(a*d1)
    kappa=mf*d2;lam=1+d2*(1-k)
    A=b-kappa*(R*bf-b)-lam*D
    Af=A/R
    u=q*(Af*lam+(bf-Af)*(b-A)/D)/(af-q*bf-e)
    T=P/u;gap=(b-a)/u
    c0=nc*(1-a)/((nc-1)*T)
    c1=(c0+u/(nc-1))/a
    c2=(mc*(b-A)/D+u)/(b*(mc-1))
    c3=(mc*(b-A)/D-1)/(A*(mc-1))
    # Actual d line, with its own refractive index at every face.
    ad=1-(nd-1)*c0*T/nd
    pd=(nd-1)*(c0-c1*ad)
    bd=ad-gap*pd
    v=-pd-(md-1)*c2*bd
    Ad=bd+D*v/md
    Fd=-v-(md-1)*c3*Ad
    return (c0,c1,c2,c3,T,gap,D,Fd,Ad,pd,ad,bd),(af,bf,Af,A,e,q,u,lam,kappa)

def lines(c,t,g,d,n,m):
    x=1-(n-1)*c[0]*t/n
    p=(n-1)*(c[0]-x*c[1])
    b=x-g*p
    v=-p-(m-1)*b*c[2]
    A=b+d*v/m
    F=-v-(m-1)*c[3]*A
    return x,p,b,A,F,A/F

def inverse(xp,glass,v,f=F):
    c0,c1,c2,c3,t,g,d,fd,A,p,a,b=invert(glass[:,0].T,glass[:,1].T,*v.T)[0]
    scale=f*fd;n=glass[:,0,1];m=glass[:,1,1]
    z=xp.stack((100.*c0/scale,100.*c1/scale,100.*c2/scale,.1*t*scale,
                .1*g*scale,.1*d*scale,xp.zeros_like(A),xp.full_like(A,.5),xp.full_like(A,f-100.)),1)
    slot=xp.where(c0>0.,10,0).astype(xp.int32)
    rear=(m-1.)*(c2-c3+(m-1.)*c2*c3*d/m)/fd
    h2=(b*t/n+g)/a;h3=(A*h2+d/m)/b
    r1=xp.maximum(6.25,6.25*a+scale*SIN*t/n)
    r2=xp.maximum(6.25*b+scale*SIN*h2,6.25*A+scale*SIN*h3)
    caps=xp.maximum(xp.maximum(abs(c0),abs(c1))*r1,xp.maximum(abs(c2),abs(c3))*r2)/scale
    chief=abs(1.+t*c1)*SIN
    extra=xp.stack((a,b,A,-t*p,t*fd,g*fd,d*fd,-p/fd,rear,c3/scale,chief,caps),1)
    keep=(xp.isfinite(z).all(axis=1)&(fd>0.)&(A>.577)&(a>.0)&(b>.0)&(t*scale>1.72)
        &(d*scale>1.72)&(g>0.)&(chief<1.)&(p<0.)&(rear>0.)&(caps<1.08))
    return z,slot,extra,keep

def forward(xp,z,glass):
    u,v,w,T,g,D,_,_,efl=z.T
    n,m=glass[:,0].T,glass[:,1].T
    x,y,w=u*.01,v*.01,w*.01
    T=T*10.;g=g*10.;D=D*10.
    _,_,_,A,Fd,_=lines((x,y,w,0.),T,g,D,n[1],m[1])
    h=(Fd-1./(100.+efl))/(A*(m[1]-1.))
    a,p,b,A,L,B=lines((x,y,w,h),T,g,D,n,m)
    return xp.stack((a[2],b[2],-p[2]*T,D*L[2],A[2]/A[0],B[2]/B[0]),1)

def cert(path):
    row=json.loads(path.read_text())
    if not row.get('eligible') or not row.get('official'):return
    front,rear=row['geometry']['elements'];surfaces=row['prescription']['surfaces']
    def c(index):
        r=surfaces[index]['radius_mm']
        return 1/Q(r) if r is not None else Q(0)
    curv=[c(x[y]) for x in (front,rear) for y in ('front_surface','back_surface')]
    t,d=[Q(j['center_thickness_mm']) for j in (front,rear)]
    n,m=[list(map(Q,j['refractive_indices_FdC']))for j in (front,rear)]
    gap=sum(Q(surfaces[j]['thickness_after_mm'])for j in range(front['back_surface'],rear['front_surface']))
    aa,pp,bb,H,F0,B=map(list,zip(*[lines(curv,t,gap,d,U,V)for U,V in zip(n,m)]))
    a=aa[2];b=bb[2];P=-pp[2]*t;D=d*F0[2];R=H[2]/H[0];k=B[2]/B[0]
    val,aux=invert(n,m,a,b,P,D,R,k)
    af,bf,Af,A,e,q,u,lam,kap=aux
    expected=[*[j/F0[2]for j in curv],t*F0[2],gap*F0[2],D,F0[1]/F0[2],H[1],pp[1]/F0[2],aa[1],bb[1]]
    assert all(j==i for j,i in zip(expected,val))
    assert af==aa[0] and bf==bb[0] and Af==H[0] and A==H[2]
    assert u==-pp[2]/F0[2] and A+lam*D==b-kap*(R*bf-b)
    assert Af*lam+(bf-Af)*(b-A)/D==u*(af-q*bf-e)/q
    out=dict(name=path.name.split('.')[0],geometry_recovery_exact=True,finite_color_zero_residual=True,
             coordinates=list(map(float,[a,b,P,D,R,k])),q=float(q),lam=float(lam),
             F_C=float(F0[2]),A_C=float(A),b_F=float(bf),a_F=float(af),A_F=float(Af))
    stop=row['prescription']['stop_surface']
    if stop<=front['front_surface'] and gap>0:
        # Exact expression for the chief-ray load, evaluated at 3 degrees.
        out['chief_load']=float(abs(1+t*curv[1]))*SIN
        assert out['chief_load']<1.
    Z=Af*lam+(bf-Af)*(b-A)/D
    K=kap+1;X=b/A
    assert Z==Af*((K-X)*lam+K*(X-1)**2*A/D)/kap
    Z0=Af*lam*(1-lam*D/(4*kap*K*A))
    assert Z-Z0==Af*K*A/(kap*D)*(X-1-lam*D/(2*K*A))**2
    B0=K*b-kap*R*bf
    W1=kap*K*(R*bf-b)**2/R
    assert Z==lam*(bf+kap*(R*bf-b)/R)+W1/D
    assert Z==lam*b*bf/B0+W1*A/(D*B0)
    out.update(W=float(Z),W_floor=float(Z0),X=float(X),K=float(K),
               F_F=float(F0[0]),B_F=float(B[0]),p_C=float(pp[2]),p_F=float(pp[0]),
               W_identity_exact=True,complete_square_exact=True)
    G=1+kap*(1-R);H0=R*m[0]/(q*n[0])
    regular=(q<1 and pp[0]<0 and pp[2]<0 and F0[2]>0 and af>0 and a>0
             and Z>0 and G<=m[0]*R and H0>G and lam>0)
    if regular:
        upper=max(Q(1),(H0-A)/(H0-G))
        maxF=upper+(upper-1)/((n[2]-1)/(n[0]-n[2])*n[0])
        assert a<=upper and af<=maxF
        lower=q*Z/((1-q)*maxF)
        assert u>=lower
        out.update(max_entrance_C=float(upper),min_abs_front_C_per_mm=float(lower*F0[2]),
                   abs_front_C_per_mm=float(abs(pp[2])))
    if ('chief_load' in out and q<1 and af>0 and pp[0]<0 and pp[2]<0 and Z>0
        and lam>0 and F0[2]>0 and R>0 and A>0):
        # Geometry-independent bounds once the two material rows and
        # the two colour cardinal data have been fixed.
        eta=b/a
        assert 1<=eta<=bf/af<1/q
        assert gap*F0[2]<=B0/lam*(1-1/eta)*(1/(q*eta)-1)
        factor=(1-q)**2/(4*q)
        cap1=(d+B[2]/lam)*factor
        assert gap<cap1
        max_a=min(Q(25),upper) if regular else Q(25)
        assert a<=max_a
        M=max(H0,G)
        Hmax=max(H0,H0+max_a*(G-H0))
        assert B0<=eta*(H0+a*(G-H0))<=eta*Hmax
        den=10**12
        root=Q(isqrt((q.numerator*den**2)//q.denominator),den)
        assert root*root<=q
        cap2=Hmax*(1/root-1)**2/(lam*F0[2])
        assert gap<=cap2
        floor=Q(0);cut=Q(0)
        for j in range(1,101):
            split=Q(j,100)
            slope=G+H0*(1/split-1)
            small=Af*(1-M/(4*kap*K*q*A))/split
            lim=min(small,1/slope) if slope>0 else small
            if lim>floor:floor=lim;cut=split
        bound=q*lam*floor/(1-q)
        assert u>=bound
        out.update(gap_mm=float(gap),gap_factor=float(factor),gap_bound_with_rear_mm=float(cap1),
              max_air_gap_mm=float(cap2),max_rear_mm=float((Hmax/q-A)/(lam*F0[2])),
              first_power_abs_lower_per_mm=float(F0[2]*bound),split=float(cut),
              rear_thickness_mm=float(d),front_thickness_mm=float(t))
        if bound>0:
            front=(max_a*(1+(n[2]-1)/Q('.052'))-n[2])/(bound*F0[2])
            assert t<front
            out['max_front_mm']=float(front)
    return out

def check():
    paths=sorted(Path('models').glob('*.report.json'))
    rows=[r for p in paths if (r:=cert(p)) is not None]
    errors=[]
    for key in ('far_X','far_Y'):
        batch=np.load('models/'+key+'.npz')
        z=batch['z'];glass=G[batch['i']]
        p=forward(np,z,glass)
        z2,ss,h,mask=inverse(np,glass,p)
        err=np.abs(z2[:,:6]-z[:,:6])
        assert err.max()<3.e-8
        errors.append(dict(name=key,n=len(p),max_error=float(err.max()),
                     max_relative_error=float(np.max(err/(1.+abs(z[:,:6]))))))
    doc=dict(cases=len(rows),records=rows,binary64=errors)
    print('exact',len(rows),'regular',sum('max_entrance_C'in r for r in rows),'roundtrip',errors)
    print('reference',next(r for r in rows if r['name']=='r2edge'))
    Path('runs/far_exact_check.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':check()
