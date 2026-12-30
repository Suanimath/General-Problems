"""Signed polyhedral first-order coordinates for a doublet. Not all
points are optically feasible. Physical lengths are in mm and curvatures
in reciprocal focal length units. p=u/f is the first outgoing momentum/mm.
"""
from d5_projective import *
def encode(X,L):
    X=np.atleast_2d(X)
    L=np.broadcast_to(L,(len(X),2,3))
    f=X[:,8]+100.
    t=X[:,3]*10./(f*L[:,0,1]);g=X[:,4]*10./f;k=X[:,5]*10./(f*L[:,1,1])
    n,m=L[:,:,1].T
    c1,c2,c3=(X[:,:3]*(f[:,None]/100.)).T
    h=1.-t*(n-1.)*c1
    u=(n-1.)*(h*c2-c1)
    B=h+u*g;z=u-(m-1.)*c3*B;A=B+k*z
    return np.column_stack([u,h*u,u*t,B*u,k*u,A,u/f])
def recover0(Y,L):
    # front, air and back reduced lengths, z and all four curvatures
    u,H,T,W,K,A,p=Y.T
    n,m=L[:,:,1].T
    t=T/u;g=(W-H)/(u*u);k=K/u;z=(A*u-W)/K
    c1=(u-H)/((n-1.)*T)
    c2=u*((T+1.)*u-H)/((n-1.)*H*T)
    c3=u*((K-A)*u+W)/((m-1.)*W*K)
    c4=-(K+A*u-W)/((m-1.)*A*K)
    return np.column_stack([t,g,k,z,A,c1,c2,c3,c4,W/u])
def decode(Y,L):
    a=recover0(Y,L)
    f=Y[:,0]/Y[:,6]
    n,m=L[:,:,1].T
    return np.column_stack([a[:,5:8]*(100./f[:,None]),f*n*a[:,0]*.1,f*a[:,1]*.1,f*m*a[:,2]*.1,
                   0.*f,.5+0.*f,f-100.])
def slack(Y,L,order,sgn):
    # sgn is three signs of H,W,A. order sign fixed by V2-V1.
    u,H,T,W,K,A,p=Y.T
    n,m=L[:,:,1].T
    y,b,a=np.broadcast_to(sgn,(len(Y),3)).T
    return np.column_stack([order*p,order*(u-99.*p),order*(101.*p-u),
            y*H,b*W,a*A,order*(T-2.*p/n),order*(K-2.*p/m),W-H,(W+A-K)*a*b])
def independent(Y,L):
    # d-line fixed aperture paraxial values via sequential transfer
    a=recover0(Y,L)
    t,g,k,z,A,c1,c2,c3,c4,B=a.T
    n,m=L[:,:,1].T
    phi1=(n-1.)*(c1-c2+t*(n-1.)*c1*c2)
    phi2=(m-1.)*(c3-c4+k*(m-1.)*c3*c4)
    h=1.-(n-1.)*c1*t
    r=h-g*phi1;U=-phi1-(m-1.)*c3*r;H=r+k*U
    P=U+(m-1.)*c4*H
    return np.column_stack([h,phi1,r,U,H,P,phi2])
def validate(tag='d5_cone',num='16000'):
    X,I=archived(int(num));L=G[I];f=X[:,8]+100.
    Y=encode(X,L)
    u,H,T,W,K,A,p=Y.T
    Z=decode(Y,L)
    a=recover0(Y,L)
    R=independent(Y,L);n,m=L[:,:,1].T
    ref=np.column_stack([H/u,-u,W/u,(u*A-W)/K,A,-np.ones_like(u),u*(W+A-K)/(A*W)])
    sgn=np.sign(Y[:,[1,3,5]]);order=np.sign(V[I[:,1]]-V[I[:,0]])
    sl=slack(Y,L,order,sgn)
    orig=np.column_stack([-order*R[:,1]/f,order*(f-99.)*p,order*(101.-f)*p,
         abs(u*R[:,0]),abs(u*R[:,2]),abs(R[:,4]),order*p*(X[:,3]*10.-2.)/n,
         order*p*(X[:,5]*10.-2.)/m,u*u*X[:,4]*10./f,R[:,6]/u*abs(A*W)])
    report=dict(total=len(X),signs=[],check={},anchor=Y[0].tolist())
    for row in np.unique(np.column_stack([order,sgn]),axis=0):
        sel=(np.column_stack([order,sgn])==row).all(1)
        report['signs'].append(dict(sign=row.tolist(),number=int(sum(sel)),pass_linear=int(sum(sel&(sl.min(1)>=-1.e-10)))))
    for label,v,r in [('geometry',Z[:,:6],X[:,:6]),('focus',R,ref),('linear',sl,orig)]:
        err=np.max(abs(v-r)/(1.+abs(r)),axis=1)
        vals=np.quantile(err,[.5,.99,.999,1.])
        report['check'][label]=dict(error=vals.tolist(),base=float(err[0]))
        print(label,vals,err[0],flush=True)
        assert vals[1]<1.e-8 and err[0]<1.e-10
    Path('runs/'+tag+'.json').write_text(json.dumps(report,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
