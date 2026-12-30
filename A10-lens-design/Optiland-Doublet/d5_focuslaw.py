"""Exact F-C focus over the entire positive-height front triangle.
The rear d-line state is frozen but both materials are arbitrary. Use
independent rational bounds before making any monotonicity assumptions.
"""
from d5_triangle import *
from r3_glass import pupil
from fractions import Fraction as Q
import r2_path as iv
def envelope(tag='d5_focuslaw',key='d5_bestApex'):
    _,_,obj=scene(key)
    u,z,B,k,_=map(Q,obj['Y'])
    A=B+k*z
    assert B>0 and B<1 and u>0 and k>0 and A>0 and abs(z)<1
    D=1-B
    P=(u-z)/B;R=(1+z)/A
    U=[]
    assert Q(float(pupil()[2][2,0,0]))>1/Q('19.11')
    for i in unique:
        f,n,c=map(Q,G[i])
        s=n-1
        K=u*Q('6.2499')/(101*s)
        r0=D/(B-K);r1=Q('18.11')*s/n
        assert 0<r0<r1 and 0<K<B
        wa=D*r1/(B*r1-D);wb=(1/K-1)*r1/(1+r1)
        H=(1+K*r1)/(1+r1)
        assert 0<wa<wb and Q('0.1')<H<B
        for N in (f,c):
            q=(N-1)/s;d=(N-n)/(s*N)
            # Denominators and the sign of dXi/dH at fixed positive p.
            assert N>1 and q>0 and 1-d*wb>0 and H-(1-H)*d>0
            guard=1+min(d,0)*(1-H)**2/(H*K)
            assert guard>0
            # Coarse interval for Xi=B_i/U_i, at arbitrary H,w in this rectangle.
            bounds=[(B+d*((w-s)*h-1/q)/(1-d*w))/u for w in(wa,wb)for h in(H,B)]
            assert min(bounds)>0
            # The two rear points are independent of the front record.
            F3=q*P;F4=q*R;thick=k*n/N
            power=F3+F4-thick*F3*F4
            through=1-thick*F4
            assert power>0 and 0<through<1
            U.append((r0,r1,wa,wb,H,K,1-d*wb,H-(1-H)*d,guard,min(bounds),max(bounds),power,through,d))
    cols=list(zip(*U))
    pmin=min(cols[9])*min(cols[11])-max(cols[12])
    assert pmin>0
    def ball(v):
        a=float(v);return [nextafter(a,-inf),nextafter(a,inf)]
    data=dict(key=key,records=len(unique),inputs=obj['Y'].tolist(),norm_f=1,
        field_hi=3.,radius='6.2499',sine=pupil()[2][2,0].tolist(),sin_inverse_upper='19.11',
        metric=['r_low','r_high','w_low','w_high','H_low','K','1-d*w_high','H_i_low','guard','Xi_low','Xi_high','power','through','delta'],
        bounds=[[ball(min(v))[0],ball(max(v))[1]]for v in cols],
        denominator=ball(pmin),denominator_exact=str(pmin),
        catalog=hashlib.sha256(np.ascontiguousarray(G[unique],'<f8').tobytes()).hexdigest())
    print('H',data['bounds'][4],'guard',data['bounds'][8],'Xi',data['bounds'][9:11],
          'denominator',data['denominator'],flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(data,indent=1)+'\n')
def spectral_parameters(L,P):
    u,z,B,k,A=P
    A=B+k*z
    N=L[:,0];M=L[:,1]
    n=N[:,1,None];m=M[:,1,None]
    s=n-1.;q=(N-1.)/s;d=(N-n)/(s*N)
    F3=(M-1.)/(m-1.)*(u-z)/B;F4=(M-1.)/(m-1.)*(1.+z)/A
    K=k*m/M
    return s,q,d,F3,F4,K
def values(L,P,r,w):
    u,z,B,k,A=P
    s,q,d,F3,F4,K=spectral_parameters(L,P)
    H=(r+w)/(r+w+r*w)
    V=(B+d*((w[:,None]-s)*H[:,None]-1./q)/(1.-d*w[:,None]))/u
    num=(1.-K*F3)*V+K
    den=(F3+F4-K*F3*F4)*V-(1.-K*F4)
    focus=num/den
    result=focus[:,0]-focus[:,2]
    return result,focus,H
def lawshape(P,r,w):
    u,z,B,k,A=P
    t=r*r/(r+w+r*w)
    return np.column_stack((-w*r/(r+w+r*w),t))
def test(tag='d5_focuscheck',key='d5_bestApex',count='32000'):
    st=time.monotonic()
    _,_,obj=scene(key)
    rng=np.random.default_rng(12936);cat=pairs(1)
    I=cat[rng.choice(len(cat),int(count),replace=False)]
    L=G[I]
    P=obj['Y'];u,z,B,k,A=P
    N=L[:,0,1];s=N-1.
    K=u*6.2499/(101.*s)
    r0=(1.-B)/(B-K);r1=18.11*s/N
    r=r0+(r1-r0)*rng.random(len(I))
    w0=(1.-B)*r/(B*r-(1.-B));w1=(1./K-1.)*r/(1.+r)
    w=w0+(w1-w0)*rng.random(len(I))
    res,focus,H=values(L,P,r,w)
    shape=lawshape(P,r,w)
    X=aslens(L,obj,shape,101.)
    _,h,p=spectral_matrices(X,L,sensor=0.)
    f2=-h[:,:,0]/p[:,:,0]
    err=np.max(abs(focus-f2),0)
    dr=values(L,P,r+1.e-16j,w)[0].imag/1.e-16
    dw=values(L,P,r,w+1.e-16j)[0].imag/1.e-16
    corner=values(L,P,r1,(1.-B)*r1/(B*r1-(1.-B)))[0]
    assert np.max(err)<1.e-8 and np.all(dr*(w-s)>0.) and np.all(dw<0.) and np.all(res<=corner)
    summary=dict(cases=len(I),seed=12936,key=key,err=err.tolist(),dw=[float(dw.min()),float(dw.max())],
        dr_quotient=[float(np.min(dr/(w-s))),float(np.max(dr/(w-s)))],upper_slack=float(np.min(corner-res)),
        potentially_within_range=int(sum(corner>=-.100000001/99.)),time=time.monotonic()-st)
    print(summary,flush=True);Path('runs/'+tag+'.json').write_text(json.dumps(summary,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
