"""Eliminate the last spherical surface centre with angular momentum.

Coordinates at the vertex plane of interface 3 in the back glass. Works with
both front stops. Full readback and any leaderboard comparisons are separate.
"""
from d5_modes import *
import d4_projection as pr
from scipy.optimize import minimize_scalar
from numpy.polynomial import Polynomial as P

def prefix(x,L,s,n,m):
    assert s in [0,10]
    p,w=pr.grid(n,m)
    theta=np.deg2rad(pr.angles)
    b=np.sin(theta)[:,None,None]
    Y=p-(s==0)*np.stack([np.zeros_like(b),np.tan(theta)[:,None,None]],-1)*pr.sag(x[0]*.01,pr.vdot(p,p))[...,None]
    t=np.stack([np.zeros_like(b),b],-1)
    idx=(1.,L[0,None,:,None],1.,L[1,None,:,None])
    B=np.ones(3);C=np.zeros(3)
    hit=[]
    for i in range(3):
        c=x[i]*.01;u,v=idx[i:i+2]
        k=np.sqrt(u*u-pr.vdot(t,t));h=k-c*pr.vdot(Y,t);r=pr.vdot(Y,Y)
        gamma=np.sqrt(h**2-c**2*r*u*u)
        aa=(v*v-u*u)/(gamma+np.sqrt(gamma**2+v*v-u*u))
        dt=c*r/(h+gamma);z=dt*k
        Y=Y+pr.multiply(dt,t)
        t=t-pr.multiply(aa*c,Y)
        W=k+aa*(1.-c*z)
        if i<2:d=x[3+i]*10.
        else:d=0.
        Y=Y+pr.multiply((d-z)/W,t)
        C=C-c*(v-u).reshape(3)*B
        B=B+C*d/np.broadcast_to(v,(1,3,1)).reshape(3)
    J=p[...,0]*b
    err=np.max(abs(Y[...,0]*t[...,1]-Y[...,1]*t[...,0]-J))
    assert err<1.e-10
    return Y,t,W,J,w,B,C

def family(x,L,s,n,m):
    Y,t,W,J,w,B,C=prefix(x,L,s,n,m)
    # R(T) and O(T) in millimetres. Excluded: final planar refraction.
    f=100+x[8]
    a=B[1];c=C[1];M=L[1,1]
    z=(1.-M)/(c+1./f)
    R=P([a*z,z*c/M])
    O=P(R.coef+[0,1])
    H=pr.multiply(W,Y)
    Z=np.broadcast_to(J,W.shape)
    return dict(Y=Y,t=t,W=W,J=Z,w=w,B=B,C=C,R=R,O=O,H=H,L=L)

def lines(u,T):
    R=u['R'](T);a=u['O'](T)
    K=u['H']+a*u['t']
    Z=u['J']
    return K,Z,R
def weighted(s,n):
    return np.sqrt(s)/.06/np.maximum(n,1.e-13)
def defect(u,T,bfd):
    K,Z,R=lines(u,T)
    v=weighted(u['w'],np.sqrt(pr.vdot(K,K)))
    p=K[...,0]*v;q=Z*v
    dot=lambda a,b:np.sum(a*b,axis=(1,2))
    a=dot(p,q)/dot(p,p)
    res=(bfd-R)*(q-a[:,None,None]*p)
    return np.sum(res**2,axis=(1,2)),a*(bfd-R),res
def linear(u,T=None):
    a=u['H'][1:,...,0];b=u['t'][1:,...,0]
    k=np.sin(np.deg2rad(pr.angles[1:]))[:,None,None]
    if T is None:v=np.sqrt(u['w'])/6.25
    else:
        K=lines(u,T)[0][1:]
        v=weighted(u['w'],np.sqrt(pr.vdot(K,K)))
    Z=u['J'][1:]
    Q=np.array([(k*a*v).ravel(),(k*b*v).ravel()]).T
    r=(Z*v).ravel()
    cf=np.linalg.lstsq(Q,r,rcond=1.e-13)[0]
    O=cf[1]/cf[0];o=u['O'].coef
    return (O-o[0])/o[1],O,float(np.linalg.norm(r-Q@cf))
def skew_check(x,L,s,n,m):
    u=family(x,L,s,n,m)
    T=x[5]*10.
    z=np.r_[x[:6],x[-1],np.zeros(7),float(s==0)]
    Y,image,centres,df,_,_=pr.residual(z,L,n,m,x[6]*.1,True)
    v,c,b=pr.lens(z,L)
    bfd=b[-1]+df
    K,Z,R=lines(u,T)
    dz=bfd-R
    assert abs(R*c[3]-1)<1.e-10
    err=np.max(abs(K[...,1]*image[...,0]-K[...,0]*image[...,1]+Z*dz))
    assert err<1.e-9,err
    low,h,res=defect(u,T,bfd)
    x0=linear(u)[0];x1=linear(u,T)[0]
    var=lambda t:np.sum(defect(u,t,60.)[0])
    opt=minimize_scalar(var,bounds=(max(2.,T-15),T+15.),method='bounded',options={'xatol':1.e-10})
    total=float(Y@Y)
    assert sum(low)<=total+1.e-10
    return dict(dispersion=L.tolist(),s=int(s),T=T,O=u['O'](T),R=R,T_linear=x0,T_weighted=x1,T_1d=opt.x,
        EFL=100+x[8],bfd=bfd,B=u['B'].tolist(),C=u['C'].tolist(),radius_law=u['R'].coef.tolist(),
        centroid=centres[:,1].tolist(),fit_centroid=h.tolist(),plane_error=err,per_field=low.tolist(),
        share=float(sum(low)/total),skew_at_60=var(T),optimized_nearby_at_60=opt.fun,score=total,skew=sum(low))

def main(tag='d5_skew'):
    data=[]
    for key in ['d4plane10','d5_twins_near','d5_twins_fold','d5_twins_far','d5_twins_same_six','d4plane0','d5_bestLift','d4alt','d4exp2','d4sag','r3split1','r2bac_0']:
        x,i,s=load(key)
        if s not in (0,10):continue
        r=skew_check(x,G[i],s,16,64)
        r['key']=key;data.append(r)
        print(key,np.round([r[k]for k in ('T','T_linear','T_weighted','T_1d','O','R')],3),round(r['skew'],8),round(r['share'],3),flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(data,indent=1)+'\n')
if __name__=='__main__':main(*sys.argv[1:])
