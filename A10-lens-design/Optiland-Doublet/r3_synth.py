"""Inverse design with a prescribed *real* axial boundary in F and C.
One scalar equation restores the d-line EFL, then a single shared sensor
position is selected analytically. No merit search over shapes or glass."""
from r3_sine import *
from r3_field import analyze as field_analyze
from base import evalcpu,NC,save,names


def final_detector(z,ii,s=10):
    q=z.copy()
    q[6]=0.
    x,st=evalcpu(q,ii,s,k=5,eps=0.)
    x=x[:-NC]
    q[6]=10.
    u=evalcpu(q,ii,s,k=5,eps=0.)[0][:-NC]-x
    if u@u<1.e-14:raise ValueError('no real pupil')
    q[6]=10.*max(-float((u@x)/(u@u)),60.-st[7])
    val,vio,info=measure(q,ii,s,5,0.)
    if abs(info[0])<1.e-12:raise ValueError('no real pupil')
    return q,val,vio,info


def targets(key):
    c,t,g=data(key)
    z,ii,s=load(key)
    assert s==10
    h=np.array([2./3.])
    f=System(report(key)).efl
    x,w=np.polynomial.legendre.leggauss(32);x=.5*(1.+x);w=.5*w
    A,B,C,D=axial(c,t,g,x)
    aa,bb,cc,dd=axial(c,t,g,h)
    # The projection on q, common to all fields for each colour.
    d=field_analyze(key)
    shift=-np.array(d['mean_D_um'])*np.sqrt(2.)/6250.
    policy={}
    policy['ideal']=(np.full(3,-1./f),np.zeros(3))
    policy['identity']=(cc[0,:,0],aa[0,:,0])
    for name,dA in [('sine',np.zeros(3)),('both',shift)]:
        y1,y2=(A+dA[None,:,None])*D-1.
        fit,_=proj(x,w,y1,y2,10)
        fs=-f*fit[1](0.)
        power=np.array([v(h[0])for v in fit])/fs
        policy[name]=(power,aa[0,:,0]+dA)
    return (c,t,g,ii),policy


def synth(fixture,policy,reference_efl=None):
    c,tt,glass,ids=fixture
    R,S,_,last=1./c
    t,gg,uu,B=tt
    n,m=glass[:,[0,2]]
    sigma=1.-B/last
    p0,h0=[v[[0,2]]for v in policy]
    q=np.full(2,np.sqrt(2./3.)*6.25)
    a=front(R,S,t,n,q)
    if reference_efl is None:
        power=gaussian(*list(1./c),*list(tt[:3]),*glass[:,1])[1]
    else:power=1./reference_efl
    def state(scale):
        p=scale*p0
        target=sigma*p+h0*np.sqrt(1.-(q*p)**2)/last
        r,s,gap,u,ok=solve_front(a,m,q,p,target,S)
        if not ok:raise ValueError('angular branch failure')
        A,F=gaussian(R,S,r,s,t,gap,u,*glass[:,1])
        return F/power-1.,np.array([r,s,gap,u,A]),p,target
    # This is an EFL root, independent of the merit, with the entrance
    # element, glass identities and design ray heights left unchanged.
    ax,bx=.999,1.
    fa=state(ax)[0]
    for it in range(14):
        fb,info,p,v=state(bx)
        if abs(fb)<5.e-14:break
        pnext=bx-fb*(bx-ax)/(fb-fa)
        ax,fa,bx=bx,fb,pnext
    if not abs(fb)<5.e-12:raise ValueError('Gaussian normalization')
    r,s,gap,u,A=info
    dd=s*(1.-sigma)
    z=np.array([100./R,100./S,100./r,t*.1,gap*.1,u*.1,10.*(dd-A/power),.5,1./power-100.])
    if min(gap,t,u,A)<=0.:raise ValueError('nonpositive geometry')
    raw,vi,st=measure(z,ids,10,5,0.)
    if st[0]==0.:raise ValueError('incomplete transmission')
    assert abs(st[3]-1./s)<1.e-10
    # The meridional construction is checked before profiling the sensor.
    ct=np.array(st[:4]);t4=np.array(st[4:8])
    ia,ib,ic,_=axial(ct,t4,glass,np.array([2./3.]))
    ca=ic[0,[0,2],0];aa=ia[0,[0,2],0]
    dp=np.max(abs(ca-p)*q);dy=np.max(abs(aa-h0*s/last)*q)
    if dp>1.e-10 or dy>1.e-8:raise ValueError('ray mismatch')
    z,rms,viol,detail=final_detector(z,ids)
    return dict(iterations=it+1,scale=bx,target_efl_mm=1./power,efl_error=fb,
        geometrical_intercept_rms_um=raw,initial_detector_mm=dd,optimized_mm=detail[7],
        rms_um=float(rms),score=float((rms/20.)**2),max_violation=float(viol),
        error_sine=float(dp),error_y_mm=float(dy),z=z.tolist(),p_target=p.tolist(),
        normalized_last_impact=v.tolist(),front_fixed_mm=[R,S,t])


def run():
    keys=['r3focus','r2pair01','r3split0','r3split1','r2fit180','r2finite','r3_cubic_collimated']
    runs=[]
    for key in keys:
        inputs,actions=targets(key)
        r={}
        for name,policy in actions.items():
            try:
                q=synth(inputs,policy)
            except ValueError as e:
                r[name]=dict(failure=str(e));continue
            print(key,name,'rms',q['rms_um'],'vio',q['max_violation'],'new plane',q['optimized_mm'])
            if key=='r3focus' and q['max_violation']<=0. and name!='identity':
                save('r3ray_'+name,np.array(q['z']),inputs[-1],10,5,0.)
            if name=='identity':
                z=load(key)[0]
                assert max(abs(np.array(q['z'])[:6]-z[:6]))<1.e-7
            r[name]=q
        runs.append(dict(key=key,results=r))
    Path('runs/r3synth.json').write_text(json.dumps(runs,indent=2)+'\n')


if __name__=='__main__':run()
