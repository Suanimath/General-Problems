"""Incident-line obstruction at the terminal sphere, in the meridional
plane of every actual 3-D ray through the centre of the last sphere.
All statistics are at the submitted plane and at the actual field centroids.
"""
from d5_last import *
def F(k,a,m):
    return np.arcsin(k/a)+np.arcsin(k/m)-np.arcsin(k)
def critical(a,m):
    assert np.all(a>1.) and np.all(m>1.)
    lo=np.zeros_like(a+m);hi=np.ones_like(lo)
    for _ in range(44):
        y=(lo+hi)*.5
        s=np.sqrt((1.-y)/(a*a-y))+np.sqrt((1.-y)/(m*m-y))-1.
        lo=np.where(s>0.,y,lo);hi=np.where(s>0.,hi,y)
    k=np.sqrt(lo)
    return k,F(k,a,m)

def analyze(key,n=16,m=64,extra=False):
    x,i,s=load(key);L=G[i];T=x[5]*10
    u=family(x,L,s,n,m)
    bfd=focus(u,T)[1]+x[6]*.1
    r=shoot(u,T,bfd,True)
    H,Z,R=lines(u,T)
    keep=u["w"]>0
    u["w"]=u["w"][keep]
    H=H[:,:,keep];Z=Z[:,:,keep];u["t"]=u["t"][:,:,keep];u["W"]=u["W"][:,:,keep]
    if R>=0.:raise ValueError(R)
    A0=1.-bfd/R
    K=np.stack((H[...,1],-H[...,0],Z),axis=-1)/R
    k=np.sqrt(pr.vdot(K,K))
    assert k.min()>0.
    axis=K/k[...,None]
    M=L[1,None,:,None]
    t0=np.concatenate([u['t'],u['W'][...,None]],-1)/M[...,None]
    t1=np.cross(axis,t0)
    q=np.pad(r['mu']/R,((0,0),(0,1)),constant_values=-A0)[:,None,None,:]
    q0=pr.vdot(q,t0);q1=pr.vdot(q,t1);q2=pr.vdot(q,axis)
    a=np.sqrt(q0*q0+q1*q1)
    phi=np.arctan2(-q1,-q0)
    kd,fm=critical(a,M)
    k0,f0=critical(A0,L[1])
    delta=np.arcsin(k)-np.arcsin(k/M)
    e=k-a*np.sin(phi+delta)
    assert np.max(abs(phi+delta))<np.pi*.5
    w=u['w']*R**2/.06**2
    outside=q2*q2*w
    within=e*e*w
    assert abs(np.sum(outside+within)-r['dist3'])<1.e-10
    # Supremum of F on [0,1], then envelope from the largest known
    # physical ray. This bound is conditional on the given incident plane.
    assert np.max(k)<1.
    qmax=k.max(axis=-1,keepdims=True)
    fm2=F(np.minimum(qmax,kd),a,M)
    fm1=np.minimum(F(qmax,a,M),0.)
    dist=np.maximum(np.maximum(phi-fm2,fm1-phi),0.)
    ymin=np.cos(np.maximum(abs(phi)+np.arcsin(qmax)-np.arcsin(qmax/M),np.arcsin(qmax/a)))
    lcr=(a*np.maximum(ymin,0.)*dist)**2*w
    assert (lcr<=within+1.e-15).all()
    fl=kd>1.e-12
    mass=u['w']/9.
    high=phi>fm
    detail=dict(axis=A0,limit=(L[1]/(L[1]-1.)).tolist(),slope=(1/A0+1./L[1]-1).tolist(),
        k_axis=k0.tolist(),angle_max_axis=f0.tolist(),over_peak_weight=float(np.sum(high*mass)),
        has_peak=float(np.sum(fl*mass)),increasing_side=float(np.sum((k<kd)*mass)),
        score=r['score'],in_plane=float(np.sum(within)),out_of_plane=float(np.sum(outside)),
        projection_deficit=r['score']-r['dist3'],above_peak_cost=float(np.sum(high*within)),envelope=float(lcr.sum()),
        per_field_in=within.sum((1,2)).tolist(),per_field_out=outside.sum((1,2)).tolist(),
        per_channel_in=within.sum(2).tolist(),per_channel_over=(high*mass).sum(2).tolist(),
        k_min=k.min(2).tolist(),k_max=k.max(2).tolist(),phi_min=phi.min(2).tolist(),phi_max=phi.max(2).tolist())
    return (detail,(k,a,M,phi,q2,kd,fm))if extra else detail

def compare(tag='d5_cusp'):
    keys=['d4plane10','d5_twins_near','d5_twins_fold','d5_twins_far','d5_twins_same_six','d4plane0','d5_bestLift','d5_bestA','d4exp2','d4sag']
    report={}
    for key in keys:
        v=analyze(key)
        print(key,round(v['axis'],6),np.round(v['slope'],5),np.round(v['k_axis'],4),
              np.round([v[k]for k in ('over_peak_weight','increasing_side','in_plane','out_of_plane','above_peak_cost','envelope')],7))
        report[key]=v
    Path('runs/'+tag+'.json').write_text(json.dumps(report,indent=1)+'\n')
if __name__=='__main__':compare(*sys.argv[1:])
