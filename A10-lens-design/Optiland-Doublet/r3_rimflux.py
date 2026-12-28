"""Symplectic formula for the infinitesimal field centroid from a rim ray.
Check the continuum integral and the official radial rule separately."""
from r3_aplanat import *
from r3_sine import axial


def flux(c,t,g,rho,f):
    n,d=media(g)
    dn=np.r_[0.,d]
    e,P,S,Y,h,p,w,K,L=trace(c,t,n,rho)
    k=Y*c;N=np.r_[1.-c*h,1.];b=np.r_[k,0.]/N
    B=np.stack([np.ones(3)*0.,np.zeros(3),np.zeros(3)])
    # Inputs are height, incident direction sine and a unit F-C increment.
    B[0,0]=1.;B[0,1]=h[0];B[1,1]=1.
    dY,dp,dw=B
    D=np.array([0.,0.,1.])
    for j in range(4):
        a=N[j]*dp+k[j]*dw-K[j]*c[j]*dY/N[j]
        dp=(w[j]*a-k[j]*n[j+1]*d[j]*D)/(N[j]*w[j]-k[j]*p[j])
        dw=(n[j+1]*d[j]*D-p[j]*dp)/w[j]
        dY=((w[j]-p[j]*b[j])*dY+L[j]*(w[j]*dp-p[j]*dw))/(w[j]-p[j]*b[j+1])
    wants=np.stack((dY,dp))
    di=1.e-23j
    args=[(n,rho+di,0.),(n,rho,di),(n+di*dn,rho,0.)]
    actual=np.stack([np.imag(np.array(trace(c,t,nn,y,s)[:2]))/di.imag for nn,y,s in args],axis=1)
    Dp=trace(c,t,n,rho+di)[-1]
    derivative=(d@(n[1:]*Dp-t)).imag/di.imag
    mixed=dY[0]*dp[2]-dY[2]*dp[0]
    err=np.max(abs(actual-wants)/(1.+abs(actual)))
    assert abs(derivative-mixed)<1.e-10 and err<1.e-10
    return dict(max_error=float(err),mixed_error=float(abs(derivative-mixed)),
        axial_response=float(dY[2]),angular_response=float(f*dp[2]),coordinates=wants.tolist())


def test(key,N=64):
    c,t,g=data(key);f=para(c,t,g)[3];R=6.25
    d=trace(c,t,media(g)[0],0.,1.e-23j)[1].imag/1.e-23
    x,w=np.polynomial.legendre.leggauss(N)
    x=(1.+x)/2.;w=w*.5
    A,B,C,D=axial(c,t,g,np.r_[x,1.])
    def av(y):return y[:,:,:-1].mean(axis=0)@w
    direct=av(B)/f-1.
    e=R*A[0,:,-1];P=R*C[0,:,-1]
    boundary=(R+f*P-d*e)/R
    correction=av((B-f)*(C+1./f)-A*(D-d))
    cauchy=np.sqrt(av((B-f)**2)*av((C+1./f)**2))+np.sqrt(av(A*A)*av((D-d)**2))
    err=np.max(abs(direct-boundary-correction))
    assert err<1.e-10 and np.all(abs(correction)<=cauchy+1.e-13)
    a=flux(c,t,g,R,f);b=flux(c,t,g,R*np.sqrt(2./3.),f)
    linear=(a['angular_response']-d*a['axial_response'])/R
    scale=1000.*f*np.sin(np.pi/60.)
    def across(x):return float((x[0]-x[2])*scale)
    return dict(key=key,n=N,D0=d,determinant=float(np.max(abs(A*D-B*C-1.))),radius=R,
         edge_e=e.tolist(),edge_P=P.tolist(),direct=direct.tolist(),boundary=boundary.tolist(),error=float(err),
         correction=correction.tolist(),bound=cauchy.tolist(),rim=a,balancing=b,
         fc_centroid_linear_um=across(direct),boundary_um=across(boundary),correction_um=across(correction),
         derivative_um=float(linear*scale),uncorrected_momentum_um=float(a['angular_response']*scale/R))


def run(tag='r3rimflux'):
    results=[]
    for item in read('runs/r3lastangle.json'):
        k=item['key'];q=test(k)
        low=test(k,16)
        q['grid_error']=max(abs(x-y)for x,y in zip(q['direct'],low['direct']))
        results.append(q)
        print(k,*[round(q[v],5)for v in ('D0','fc_centroid_linear_um','boundary_um','correction_um',
                                        'derivative_um','uncorrected_momentum_um')])
    out=dict(tests=results)
    for key in ('error','grid_error','determinant'):out[key]=max(d[key]for d in results)
    for key in ('boundary_um','derivative_um','uncorrected_momentum_um'):
        delta=np.array([d['fc_centroid_linear_um']-d[key] for d in results])
        out[key]=dict(median=float(np.median(abs(delta))),maximum=float(np.max(abs(delta))))
    print('errors',{k:v for k,v in out.items()if k!='tests'})
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

