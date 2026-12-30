"""Surface/space closed form for the regularised small-aperture endpoint.
No angular probes and no sampled pupil. Uses the same physical units as
d5_stoplaw, with an independent action calculation for every coefficient.
"""
from d5_stoplaw import *
def moments(x,I):
    x=np.atleast_2d(x)
    c,d,nm,L,p=optical(x,I)
    n,m=nm[:,:4],nm[:,1:]
    a,b,u,v=p.transpose(2,0,1)
    Q=c*(m-n);U=u-Q*a;V=v-Q*b
    K=u+n*c*a;H=v+n*c*b
    T=Q/(n*m);J=n*m*c*c;W=d/(m*m*m)
    f=100.+x[:,8]
    S=T*(2*a*a*K*K-J*a**4)+W*U**4
    C=T*(a*b*K*K+a*a*K*H-J*a**3*b)+W*U**3*V
    D=T*(a*a*H*H+b*b*K*K-J*a*a*b*b)+W*U*U*V*V
    E=T*(4*a*b*K*H-2*J*a*a*b*b)+2*W*U*U*V*V
    B=T*(a*b*H*H+b*b*K*H-J*a*b**3)+W*U*V**3
    M=-.5*f[:,None]*np.column_stack([g.sum(1)for g in (S,C,D,E,B)])
    check=np.column_stack([M[:,2]-.5*M[:,3]+.5*f*T.sum(1),abs(a*H-b*K-1.).max(1)])
    # First variations of paraxial transfer due to each material.
    z=np.zeros((5,2));z[1,0]=z[3,1]=1.
    src=-c*a;ret=U*d/(m*m)
    def derivative(X,Y):
        return f[:,None]*((src*X)@(z[1:]-z[:-1])+(ret*Y)@z[1:])
    A=derivative(a,U);B=derivative(b,V)
    delta=L-L.mean(axis=2,keepdims=True)
    r=np.einsum('bkc,bk->bc',delta,A)
    w=np.einsum('bkc,bk->bc',delta,B)
    return M,r,w,p,check,A,B
def quartic(h,u,v,beta=1.):
    # Untranslated coefficients in ascending powers of physical pupil
    # shift t. In particular S=0 is a quadratic, never use a division by S.
    S,C,D,E,H=h.T;A=D+.5*E
    p1=R**6/36;p2=2*R**4*T1/3;p3=.5*R**2*TV;p4=.125*R**2*T2
    u2=beta**2*np.mean(u*u,axis=-1)
    uv=beta**2*np.mean(u*v,axis=-1)
    v2=beta**2*np.mean(v*v,axis=-1)
    r=p3*A+p4*E
    w=p1*S*S+p2*C*C+p3*A*A+p4*E*E+.5*R**2*u2+T1*v2
    l=-2*p2*C*S-8*C*r-2*T1*uv
    a=p2*S**2+4*S*r+16*C*C*(p3+p4)+T1*u2
    b=-16*S*C*(p3+p4)
    k=4*(p3+p4)*S**2
    return 2500.*np.column_stack([w,l,a,b,k])
def test(tag='d5_action'):
    from d5_stationary import pools
    tic=time.monotonic()
    x,i,_,_=pools()
    A=moments(x,i);B=rays(x,i)
    err={}
    for j in [0,1,2,3,5,6]:
        err[str(j)]=np.max(abs(A[j]-B[j]),axis=0).tolist()
    h,u,v,p,c,*_=A
    Q=quartic(h,u,v)
    pe=np.max(abs(c),axis=0);print('surface',pe,err['0'],err['5'],err['6'],flush=True)
    values={}
    for s in [0,1,2,3,4,10,11]:
        t=shift(p,x,s)
        form=np.zeros(len(x))
        for g in Q.T[::-1]:form=g+form*t
        def eval5(M):return pdf(*M[:3],t).sum(1)
        ok=np.isfinite(form)&(abs(t)<2000.)
        pv=eval5(A);sampled=eval5(B)
        direct=float(np.max((abs(pv-form)/np.maximum(.001,pv))[ok]))
        rel=float(np.max((abs(pv-sampled)/np.maximum(.001,pv))[ok]))
        differences=[]
        for r in np.arange(0,len(i),227):
            try:q,_,_=ray(x[r],i[r],s,0.,1.,2,4)
            except ArithmeticError:continue
            differences.append(float(abs(q@q-pv[r])/max(.001,pv[r])))
        values[s]=[int(sum(ok)),direct,rel,len(differences),max(differences,default=0.)]
        print('slot',s,values[s],flush=True)
    assert max(k[-1]for k in values.values())<1.e-8
    obj=dict(inputs=len(x),degree_drop=int(sum(Q[:,4]==0.)),discrepancies=err,petzval_and_determinant=pe.tolist(),
             checks=values,elapsed=time.monotonic()-tic)
    Path('runs/'+tag+'.json').write_text(json.dumps(obj,indent=1)+'\n')
if __name__=='__main__':test(*sys.argv[1:])

