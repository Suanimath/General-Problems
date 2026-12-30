"""The five monochromatic and two chromatic response coefficients.
Dimensioned in mm. Finite cubic identities use no small numerical step.
"""
from d5_allstop import *
from numpy.polynomial import Polynomial as Poly
sin2=np.sin(np.deg2rad([0.,1.5,3.]))**2
R=6.25;T1=sin2.mean();T2=np.mean(sin2**2);TV=sin2.var()
def optical(x,I):
    # Broadcast arbitrary list of geometries. Curvature determined by EFL.
    x=np.atleast_2d(x);L=G[np.atleast_2d(I)]
    f=x[:,8]+100.;c=np.zeros((len(x),4));c[:,:3]=x[:,:3]/100.
    d=np.zeros_like(c);d[:,:3]=x[:,3:6]*10.
    Z=np.ones(len(x));n=np.stack([Z,L[:,0,1],Z,L[:,1,1],Z],1)
    a,u,b,v=Z,0.*Z,0.*Z,Z
    dirs=[]
    for j in range(4):
        dirs.append([a,b,u,v])
        if j==3:
            c[:,3]=(u+1./f)/((1.-n[:,3])*a)
            d[:,3]=a*f
        p=(n[:,j+1]-n[:,j])*c[:,j]
        u=u-p*a;v=v-p*b
        a=a+d[:,j]/n[:,j+1]*u;b=b+d[:,j]/n[:,j+1]*v
    assert np.max(abs(a))<1.e-8 and np.max(abs(b-f))<1.e-6
    return c,d,n,L,np.array(dirs).transpose(2,0,1)
def rays(x,I):
    c,d,g,L,pre=optical(x,I)
    f=np.atleast_2d(x)[:,8,None]+100.
    # First seven d-line probes interpolate the geometric transfer cubic.
    # Last four measure exact coefficients of the two changes of index.
    X=np.array([1.,1.,0.,0.,0.,1.,1.,1.,0.,1.,0.])[None,:]
    Y=np.array([0.,0.,0.,1.,-1.,1.,1.,0.,0.,0.,0.])[None,:]
    s=np.array([0.,1.,1.,1.,1.,1.,-1.,0.,1.,0.,1.])[None,:]
    zero=0.*s;dn=np.zeros((5,len(s[0])))
    dn[1,[7,8]]=1.;dn[3,[9,10]]=1.
    p=zero;q=s;dx=-.5*s*s*X;dy=-.5*s*s*Y;du=zero;dv=zero
    for j in range(4):
        h=c[:,j,None];dist=d[:,j,None];n=g[:,j,None];m=g[:,j+1,None]
        inc2=(p+h*X)**2+(q+h*Y)**2
        dz=h*(X*X+Y*Y)/(2*n*n)
        delta=dn[j+1]-dn[j]+.5*(1./n-1./m)*inc2
        ratio=(m-n)/n
        dw=dn[j]-(p*p+q*q)/(2.*n)
        lead=(delta-ratio*dw)/n
        A=lead*X+ratio*(dx+p*dz);B=lead*Y+ratio*(dy+q*dz)
        p=p-h*ratio*X;q=q-h*ratio*Y;du=du-h*A;dv=dv-h*B
        X=(1.+ratio)*X+dist*p;Y=(1.+ratio)*Y+dist*q
        dx=dx+A+dist*du;dy=dy+B+dist*dv
    dy=dy+.5*f*s*(p*p+q*q)
    S=dx[:,0];C=dy[:,1]-dy[:,2];D=dx[:,1]-S
    E=.5*(dy[:,3]-dy[:,4])-S-D
    check=np.column_stack([.5*(dx[:,5]-dx[:,6])-2*C,
                 .5*(dy[:,3]+dy[:,4])-dy[:,2]-3*C])
    U=dx[:,[7,9]]-S[:,None];V=dy[:,[8,10]]-dy[:,2,None]
    delta=(L-L.mean(axis=2,keepdims=True))
    u=np.einsum('bkc,bk->bc',delta,U)
    v=np.einsum('bkc,bk->bc',delta,V)
    return np.column_stack([S,C,D,E,dy[:,2]]),u,v,pre,check,U,V
def pdf(h,u,v,t=0.,beta=1.):
    S,C,D,E,H=h.T
    P=D-.5*E;co=C-t*S;Q=E-4*t*C+2*t*t*S
    return 2500.*np.column_stack([
        (R**6/36)*S*S,(2*R**4*T1/3)*co**2,
        (.5*R**2*TV)*(P+Q)**2,(.125*R**2*T2)*Q**2,
        (.5*R**2*beta**2)*np.mean(u*u,axis=-1),
        (T1*beta**2)*np.mean((v-np.asarray(t)[...,None]*u)**2,axis=-1)])
def shift(pre,x,slot):
    if slot in [0,10]:return np.zeros(len(x))
    if slot in [1,2,3,11]:
        j=3 if slot==11 else slot
        return pre[:,j,1]/pre[:,j,0]
    assert slot==4
    a,b,u,v=pre[:,1,:].T
    a2,b2,u2,v2=pre[:,2,:].T
    w=x[:,7]
    return (b+(b2-b)*w)/(a+(a2-a)*w)
def reduce4(h,u,v,beta=1.):
    S,C,D,E,H=h.T
    P=D-.5*E
    t=C/S;K=E-2*C*t
    p1=R**6/36;p2=2*R**4*T1/3;p3=.5*R**2*TV;p4=.125*R**2*T2
    u2=beta**2*np.mean(u*u,axis=-1)
    uv=beta**2*np.mean(u*v,axis=-1)
    a=4*(p3+p4)*S**2
    b=p2*S**2+4*S*(p3*(P+K)+p4*K)+T1*u2
    k=2*T1*(t*u2-uv)
    w=pdf(h,u,v,t,beta).sum(axis=1)
    return np.column_stack([t,2500*a,2500*b,2500*k,w])
def critical(row):
    t,a,b,c,d=row
    roots=Poly([c,2*b,0.,4*a]).roots()
    return sorted([float(t+z.real)for z in roots if abs(z.imag)<1.e-7]),8*b**3+27*a*c*c
def run(tag='d5_stoplaw',src='d5_sphAFit'):
    A=np.load('models/'+src+'.npz')
    x0,i0,s0=load('d5_bestApex')
    x=np.vstack([x0,A['z']]);I=np.vstack([i0,A['I']])
    good=np.isfinite(x).all(1)
    if 'cost'in A:good[1:]&=A['cost']<1.e6
    x=x[good];I=I[good]
    h,u,v,p,c,U,V=rays(x,I)
    typ=reduce4(h,u,v)
    ok=np.abs(h[:,0])>1.e-10
    stats={};checks=[];anchor={}
    for k in (10,0,1,2,3,4,11):
        ts=shift(p,x,k);vals=pdf(h,u,v,ts).sum(axis=1)
        l,a,b,e,d=typ.T;y=ts-l
        dis=np.abs(vals-(((a*y*y+b)*y+e)*y+d))/np.maximum(vals,1.e-5)
        errors=[];refs=[]
        for j in range(0,len(x),13):
            try:r,g,z=ray(x[j],I[j],k,0.,1.,3,5)
            except ArithmeticError:continue
            errors.append(abs(r@r-vals[j])/max(vals[j],1.e-5))
            if not j:
                try:
                    q0,g0,t0=ray(x[j],I[j],k,1.,1.,9,16)
                    refs.extend([q0@q0,g0.min()])
                except ArithmeticError:pass
        stats[k]=dict(points=len(errors),max_err=max(errors,default=0.),depressed_error=float(max(dis[ok])))
        anchor[k]=[ts[0],vals[0]]+refs
        print(k,stats[k],anchor[k],flush=True)
        checks.extend(errors)
    assert max(checks)<2.e-8
    disc=8*typ[:,2]**3+27*typ[:,1]*typ[:,3]**2
    roots,sig=critical(typ[0]);print('roots',roots,'discriminant term',sig,'count 3',sum((disc<0)&ok),'of',len(x))
    print('basis identity',np.max(abs(c),axis=0))
    obj=dict(source=src,base='d5_bestApex',count=len(x),regular=int(sum(ok)),three_root=int(sum((disc<0)&ok)),
        checks=stats,anchor=anchor,transfer=h[0].tolist(),colors=[u[0].tolist(),v[0].tolist()],depressed=typ[0].tolist(),
        roots=roots,discriminant_term=sig,coma_identity_max=np.max(abs(c),axis=0).tolist(),
        proper_stops=['surface 1','surface 2','surface 3','surface 4','air gap','plane at first vertex','plane at last vertex'])
    Path('runs/'+tag+'.json').write_text(json.dumps(obj,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])

