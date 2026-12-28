"""Response matching on true, physically aimed pupils.

All field/color/radius/azimuth components refer to the same normalized
pupil point. The reference tangent is from an unexportable external stop.
The linear image changes here occur at one reoptimized common sensor.
"""
from d4_native import *
from scipy.linalg import solve_triangular

def sample(x,g,s,n=16,m=64):
    r,v,u=trace(x,g,s,n,m,full=True)
    # Native uses x=sin(), y=cos(). Restore x=cos(),y=sin() for projection.
    t=r.reshape(3,3,-1,2)[:,:,1:-3].reshape(3,3,n,m,2)
    ix=(m//4-np.arange(m))%m
    t=t[:,:,:,ix,:].reshape(3,3,n*m,2)
    return np.concatenate((np.zeros((3,3,1,2)),t),axis=2).ravel(),v,u

def setup4(key):
    x,i,s=load(key)
    G0=G[i]
    r,sl,k=sample(x,G0,s)
    def eval4(a):
        b=x.copy()
        b[:6]+=a[:6];b[8]+=a[6]
        b[7]+=a[7] if s==4 else 0.
        g=G0+a[8:].reshape(2,3)@inv.T
        return sample(b,g,s)
    def columns(h):
        rows=[]
        for j,q in enumerate(np.eye(14)):
            if j==7 and s!=4:
                rows.append(np.zeros(len(r)+len(sl)))
                continue
            try:
                y,c,_=eval4(h*q)
                z,d,_=eval4(-h*q)
                rows.append(np.r_[y-z,c-d]/(2.*h))
            except ArithmeticError:
                # At a zero air gap, fractional endpoint or tangent
                # surface a negative probing step can be undefined.
                direction=-1. if (j==7 and x[7]>.5) else 1.
                y,c,_=eval4(direction*h*q)
                z,d,_=eval4(2.*direction*h*q)
                rows.append(np.r_[4.*y-z-3.*r,4.*c-d-3.*sl]/(2.*direction*h))
        return np.array(rows).T
    A=columns(1.e-5);B=columns(5.e-6)
    D=(4.*B-A)/3.
    return (r,sl,k),D[:-len(sl)],D[-len(sl):],eval4,G0,float(np.linalg.norm(A[:-len(sl)]-B[:-len(sl)])/np.linalg.norm(A[:-len(sl)]))


def match(J,target,B,indices):
    W=J[:,indices]
    scale=np.linalg.norm(W,axis=0)
    q,r=np.linalg.qr(W/scale,mode='reduced')
    w=q.T@target
    C=solve_triangular(r.T,(B[:,indices]/scale).T,lower=True).T
    n=np.linalg.norm(C,axis=1);good=np.flatnonzero(n>1.e-10)
    U=C[good]/n[good,None]
    if len(good):
        mu=nnls(U.T,-w,maxiter=3000)[0]
        z=w+U.T@mu
    else:mu=np.empty(0);z=w
    a=np.zeros(14)
    a[indices]=solve_triangular(r,z)/scale
    achieved=J@a
    checks=dict(cond=float(np.linalg.cond(r)),dual=int(np.sum(mu>1.e-12)),
      complementarity=float(np.max(abs((U@z)*mu),initial=0.)),slack=float(np.min(U@z,initial=0.)),
      fit=float(1.-np.sum((achieved-target)**2)/(target@target)),
      residual_orthogonality=float(achieved@(target-achieved)))
    assert checks['slack']>-1.e-10 and abs(checks['residual_orthogonality'])<1.e-10
    return a,achieved,checks

def project4(tag='d4legal',keys='r3limit,d4plane0,d4alt,d4sag,d4sagCap,d4exp2,d4contractI,d4contractR,d4stop1,d4stop2,d4stop4',keep_expansion='0'):
    data=np.load(P/'d4project.npz')
    R=data['R'];y=data['J'][:,13]
    assert len(y)==3*3*(16*64+1)*2
    hull=ConvexHull(G[unique]@C.T)
    A=hull.equations[:,:3];b=hull.equations[:,3]
    out={}
    t=time.monotonic()
    for key in keys.split(','):
        x,i,s=load(key)
        (r,sl,k),J,K,Q,H,err=setup4(key)
        if key=='r3limit':
            assert np.max(abs(R-r))<1.e-10
            JR=J[:,[0,1,2,3,4,5,6,8,9,10,11,12,13]]
            assert np.linalg.norm(JR-data['J'][:,:13])<1.e-5

        constraints=np.flatnonzero((sl<2.e-5)&(np.arange(len(sl))!=21))
        if int(keep_expansion):
            # Treat this anchor's height as a one-sided continuation bound.
            assert k[16]>1.
            constraints=np.union1d(constraints,[20])
        contact=K[constraints]
        if s==4 and min(x[7],1.-x[7])<2.e-5:
            contact=np.vstack([contact,(1. if x[7]<.5 else -1.)*np.eye(14)[7]])
        spectral=[]
        for j in range(2):
            signed=A@(C@H[j])+b
            rows=np.where(signed> -2.e-10)[0]
            F=np.zeros((len(rows),14))
            F[:,8+3*j:11+3*j]=-A[rows]
            spectral.append(F)
        base=list(range(7+int(s==4)))
        profiles={}
        for dim,name in [(0,'shape'),(1,'shape_and_front'),(2,'shape_and_rear'),(3,'both')]:
            cols=base+([8,9,10] if dim&1 else [])+([11,12,13] if dim&2 else [])
            B=np.vstack((contact,*spectral))
            d,tangent,diag=match(J,y,B,cols)
            slope=float(2.*r@tangent)
            diag.update(direction=d.tolist(),own_rate=slope,reference_rate=float(2.*R@tangent),trials=[])
            for step in (.0001,.01,.1):
                g=H+step*d[8:].reshape(2,3)@inv.T
                outside=float(np.max(g@C.T@A.T+b))
                try:
                    y1,g1,a1=Q(step*d)
                except ArithmeticError:continue
                diag['trials'].append(dict(size=step,actual=y1@y1,actual_change=y1@y1-r@r,
                     distance=float(np.linalg.norm(y1-r-step*y)),slack=float(min(g1)),hull=outside,
                     higher_order=float(np.linalg.norm(y1-r-step*tangent))))
            profiles[name]=diag
        out[key]=dict(slot=int(s),materials=[names[j]for j in i],score=r@r,baseline_delta=float(r@r-R@R),
           reference_distance=float(np.linalg.norm(r-R)),contact=constraints.tolist(),derivative_estimate=err,
           min_slack=float(min(sl)),profiles=profiles)
        print(key,s,*[(name,round(profiles[name]['fit'],6),float('%.5g'%profiles[name]['own_rate'])) for name in ('shape','both')],flush=True)
        P.joinpath(tag+'_projection.json').write_text(json.dumps(dict(cases=out,elapsed=time.monotonic()-t),indent=1)+'\n')
if __name__=='__main__':project4(*sys.argv[1:])

