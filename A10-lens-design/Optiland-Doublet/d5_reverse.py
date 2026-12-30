"""Rule out H<0 at fixed (u,z,B,k) via an actual axial rim ray,
without assuming the signs of the F and C paraxial powers."""
from d5_focuslaw import *
def constants(tag='d5_reverse',src='d5_focuslaw'):
    tic=time.monotonic()
    a=json.load(open('runs/'+src+'.json'))
    assert a['catalog']==hashlib.sha256(np.ascontiguousarray(G[unique],'<f8').tobytes()).hexdigest()
    u,z,B,k,_=map(Q,a['inputs']);A=B+k*z
    assert u>0 and A>0 and B>0 and z<0 and z>-1 and k>0
    P=(u-z)/B;R4=(1+z)/A
    assert P>0 and R4>0
    angles=pupil()[2]
    rim=np.load('runs/r3_pupil.npz')['rim']
    assert Q(6.25)*Q(rim[0,0])>=Q('6.2499') and rim[0,1]==0
    assert Q(angles[2,0,0])>1/Q('19.11')
    p=Q('6.2499')/101
    L=1/p;U=u*p
    assert 0<U<1
    maxm=max(Q(G[i,1])for i in unique)
    allowance=(1-U)*u*(maxm-1)/P-B*U
    assert allowance>0
    front=[];rear=[]
    for i in unique:
        Fd,n,Cd=map(Q,G[i])
        s=n-1
        assert Fd>n>Cd>1
        K=u*p/s
        top=Q('20.11')*s/n
        assert top>1
        # w=-p_front*R/u in this branch.
        wabs=1+2/K
        q=(Cd-1)/s
        dc=(Cd-n)/(s*Cd)
        assert 1+dc*wabs>0
        # V=R/(R-1). Its upper bound follows from J2<=1.
        V=s*(1/U-1)
        assert V>1
        low=(top/(top-1))**2
        assert low>1/q
        high_lead=n*s*allowance/(2*U**3)
        high_const=V*(V-1)+s*V/U-s
        W=high_lead+high_const
        assert low<W
        # Xi_C=(B+d*(W-1/q)/(1-d*w))/u.
        Ximin=(B+dc*W/(1+dc*wabs))/u
        front.append((low,W,V,1+dc*wabs,q*low,Ximin,top,high_lead,high_const))
        V2=[]
        for m in (Fd,Cd):
            q=(m-1)/s
            P3=q*P;P4=q*R4;K2=k*n/m
            phi=P3+P4-K2*P3*P4
            D=1-K2*P4
            assert D>0 and phi>0 and phi*B/u-D>0
            a0=(1-K2*P3)/phi
            a1=a0+1/(phi*(phi*B/u-D))
            V2.append((a0,a1,phi,D))
        f,c=V2
        rear.append((c[1]-f[1],c[0]-f[0],c[2],c[3]))
    Ximin=min(r[5]for r in front)
    assert Ximin<0
    cgap=min(v[0]for v in rear)
    dgap=min(-v[1]+1/(v[2]*(v[3]-v[2]*Ximin)) for v in rear)
    assert min(cgap,dgap)*99>Q('.100000001')
    def bounds(z):
        return [[nextafter(float(min(u)),-inf),nextafter(float(max(u)),inf)]for u in zip(*z)]
    out=dict(conditions=a['inputs'],src=src,digest=hashlib.sha256(Path('runs/'+src+'.json').read_bytes()).hexdigest(),
        angular=angles[2,0].tolist(),rim=listed(rim[0]),front_records=len(front),rear_records=len(rear),
        front_key=['W_min','W_max','V_max','1-d_C*w','q_C*W_min','Xi_C_min','R_max','main','rest'],
        front=bounds(front),rear_key=['D_C0-D_F0','D_Cinf-D_Finf','Phi_C','D_C'],rear=bounds(rear),
        positive_denominator_mm=nextafter(float(99*cgap),-inf),
        negative_denominator_mm=nextafter(float(99*dgap),-inf),
        exact=[str(Ximin),str(cgap*99),str(dgap*99)],elapsed=time.monotonic()-tic)
    print('WC',out['front'][:6],'two sign bounds in mm',out['positive_denominator_mm'],out['negative_denominator_mm'],flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
def listed(x):return x.tolist()
def sample(tag='d5_revtest',src='d5_focuslaw',count='120000'):
    P=np.array(json.load(open('runs/'+src+'.json'))['inputs'])
    u,z,B,k,A=P
    rng=np.random.default_rng(86722);cnt=int(count)
    j=rng.choice(unique,(cnt,2))
    n,m=G[j,1].T;s=n-1.
    f=rng.uniform(99.,101.,cnt)
    rho=6.25*.999999/f
    R=1.+(20.11*s/n-1.)*rng.random(cnt)**1.7
    t=np.exp(rng.uniform(-1.,10.,cnt))
    Y=-(t+R)/(R-1.)
    x=Y*u/t
    h=t/u;g=(B-1.-Y)/u
    c1=-x/s;c2=-R/s/h
    valid=(abs(c1)*6.25<f)&(abs(c2)*6.25<f)
    sigma=c1*rho
    M=n*R-s;beta=R*(R-1.)/(t+R)
    with np.errstate(invalid='ignore',divide='ignore'):
        a=sigma*(np.sqrt(n*n-sigma*sigma)-np.sqrt(1.-sigma*sigma))
        J=a*M/s-beta*(sigma+a)
        J0=u*rho/s*(M+R/t)/(R-1.)
        valid&=J<=1.
        D=np.sin(np.arcsin(J/n)+np.arcsin(a/n))
        w=(s*J-a)/n
        p2=J*np.sqrt(1.-D*D)-np.sqrt(1.-J*J)*D
        L3=(J-p2)/c2+g*p2
        Lalt=(B*p2+(a-s*sigma)/n+(1.+t*M/R)*(p2-w)/(R-1.))/u
        # Independent vertex-plane meridional trace. The first face has
        # positive curvature and the second may have its sign reversed.
        xp=rho.copy();rp=np.zeros(cnt);rz=np.ones(cnt);good=valid.copy()
        for c,T,eta in [(c1,n*h,1./n),(c2,g,n)]:
            dot=rz-c*xp*rp
            inc=np.sqrt(dot*dot-(c*xp)**2)
            dz=c*xp*xp/(dot+inc)
            yy=xp+dz*rp
            mu=np.sqrt(1.-eta*eta*(1.-inc*inc))-eta*inc
            rp,rz=eta*rp-mu*c*yy,eta*rz+mu*(1.-c*dz*rz)
            # Shift to the next plane by the signed geometric cap sag.
            correct=(1.-np.sqrt(1.-(c*yy)**2))/c
            xp=yy+rp*(T-correct)/rz
            good&=np.isfinite(xp)&(rz>0.)
        good&=np.isfinite(p2)
        C3=(u-z)/(B*(m-1.))
        whole=good&(p2+C3*L3<=1.)
        errs=[(J-J0)[valid].min(),(w-u*rho)[valid].min(),
              (p2-w-J*J*u*rho/(2.*n))[valid].min()]
        diffs=[np.max(abs((L3-Lalt)/(1.+abs(L3)))[valid]),np.max(abs(rp-p2)[good]),
                np.max(abs((xp*rz-L3)/(1.+abs(L3)))[good])]
        W=(n*R-s+R**2/t)*(t+1)/(R-1.)**2
    assert min(errs)>-1.e-11 and max(diffs)<1.e-8
    out=dict(count=cnt,sample=int(valid.sum()),passed=int(whole.sum()),minima=errs,errors=diffs,
             peak=float(W[whole].max(initial=0.)),seed=86722)
    print(out,flush=True);Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
