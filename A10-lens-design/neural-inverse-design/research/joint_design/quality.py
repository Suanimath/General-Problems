"""Common image plane, no ray pruning, no automatic refocus or scaling.
Extra color and field checks are not part of the 3e training merit."""
from eligible import *

@lru_cache(maxsize=10)
def disk(radial,angular):
    """Unit area probability measure. Gauss-Legendre on radius squared."""
    u,w=np.polynomial.legendre.leggauss(radial)
    t=2.*np.pi*np.arange(angular)/angular
    v=np.column_stack((np.cos(t),np.sin(t)))
    return (np.sqrt(.5+.5*u)[:,None,None]*v).reshape(-1,2),np.repeat(.5*w/angular,angular)

def audit_fields(spec,h):
    return np.unique(np.r_[np.linspace(0.,1.,h),5./7.])*spec[2]
def dense(x,g,spec=BASE_SPEC,nr=8,nt=24,nh=15):
    z=indices(g)
    require(np.max(abs(z[1]-x[19:]))<2e-13,'glass mismatch')
    h=audit_fields(spec,nh)
    p,w=disk(nr,nt)
    core=rows(h,p)
    t=np.linspace(0.,np.pi,nt+1)
    support=np.vstack([np.zeros((1,2)),np.column_stack((np.sin(t),np.cos(t)))])
    test=rows(h,support)
    steps=[];data=[];hei=[];cos=[]
    for i,n in enumerate(z):
        values,info=trace(x,np.vstack([core,test]),spec[1],False,n)
        steps.append(info[104]);cos.append(info[105]);hei.append(info[106::26].copy())
        data.append(values[:len(core),:,0].reshape(len(h),len(p),2))
        if i==1:chief_y=values[len(core):,1,0].reshape(len(h),-1)[:,0]
    info[106::26]=np.max(hei,axis=0)
    gap,r,cap=gaps(x,info,jac=False)
    gap1,r1,cap1=gaps(x,info,.01,False)
    A=np.stack(data)
    weights=w[None,None,:,None]
    centroid=np.sum(A*weights,axis=2)
    polypos=np.mean(centroid,axis=0)
    source=np.sum((A-centroid[:,:,None,:])**2*weights,axis=(2,3))
    shift=np.sum((centroid-polypos)**2,axis=2)
    mono=1000*np.sqrt(source)
    poly=1000*np.sqrt(np.mean(source+shift,axis=0))
    color=np.ptp(centroid[:,:,1],axis=0)*1000.
    ideal=spec[0]*np.tan(np.deg2rad(h))
    distortion=(chief_y[1:]/ideal[1:]-1.)*100.
    return dict(spec=spec,h=h,nr=nr,nt=nt,nh=nh,efl=info[0],pupil=abs(info[0])/spec[1],
       min_steps=steps,min_cos=cos,semi=cap,semi1=cap1,gaps=gap,gaps1=gap1,
       min_forward=min(steps),min_gap=min(gap),min_gap1=min(gap1),min_cosine=min(cos),
       centroid=centroid[:,:,1],ideal=ideal,chief=chief_y,max_distortion_pct=max(abs(distortion)),
       mono=mono,worst_d=max(mono[1]),poly=poly,worst_poly=max(poly),
       max_lateral_um=max(color),color=color,length_mm=np.sum(x[8:19]))
def summary(key,z):
    print(key,*[round(z[a],5) for a in ('efl','min_forward','min_gap1','worst_d','worst_poly','max_lateral_um','max_distortion_pct')],flush=True)

def trial():
    root=DATA/'J05'
    guard=Guard(root)
    t=read(root/'repair.json')
    t['public']=dict(q=PAPER,glasses=PAPER_G)
    if (DATA/'J01/report.json').exists():t['native']=read(DATA/'J01/report.json')
    results={}
    for i,(k,v) in enumerate(t.items()):
        g=v['glasses'];x=pack(v['q'],indices(g)[1])
        a=dense(x,g);summary(k,a)
        results[k]=a
        save(root/'quality.json',results)
        guard.tick(i+1,len(t))
if __name__=='__main__':trial()

