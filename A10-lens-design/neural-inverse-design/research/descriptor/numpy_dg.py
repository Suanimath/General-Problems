"""Strict no-mask independent Double Gauss audit. Only NumPy and the recorded
catalog. Explicitly reject unsupported ray events instead of matching drops.
"""
from base_dg import *
def indices(ids):
    g=np.asarray(ids,dtype=int)
    require(len(g)==6 and min(g)>=0 and max(g)<120 and (g==ids).all(),'glass ids')
    n=np.ones((12,3))
    n[[1,3,4,7,8,10]]=catalog()[0][g]
    return n

def data(v):
    q=np.asarray(v['q'],float)
    c=np.zeros(11)
    c[[0,1,2,3,4,6,7,8,9,10]]=1./q[:10]
    d=np.r_[q[10:14],14.2530593,12.4281291,q[14:18]]
    n=indices(v['ids'])
    # height / slope, not the reduced-angle parameterization of the search.
    A=np.eye(2)
    for i,k in enumerate(c):
        if i==5:ep=A[0,1]/A[0,0]
        a=n[i,0]/n[i+1,0]
        A=np.array([[1.,0.],[k*(a-1.),a]])@A
        if i<10:A=np.array([[1.,d[i]],[0.,1.]])@A
    f=-1./A[1,0];b=f*A[0,0]
    require(v['free']==(len(q)==19),'sensor mode')
    return c,np.r_[d,q[-1] if v['free']else b],n,f,b,ep

@lru_cache(maxsize=1)
def rays():
    p=np.mgrid[-15:16,-15:16].reshape(2,-1)
    xy=np.c_[p[:,(p*p).sum(axis=0)<=225]/15.,[0.,0.]]
    require(xy.shape==(2,710),'disk')
    angles=np.deg2rad([0.,9.8,14.])
    # Last 6 rays are the d-line meridional auxiliaries.
    h=np.r_[np.repeat(angles,710*3),np.repeat([-angles[2],0.,angles[2]],2)]
    k=np.r_[np.tile(np.repeat(np.arange(3),710),3),np.zeros(6,int)]
    a=np.c_[np.tile(xy,(1,9)),np.array([[0.]*6,[-1.,1.]*3])]
    return a*(33.33*.5),h,k

def propagate(c,d,n,ep,p,h,k):
    nx,ny=0.,np.sin(h);nz=np.cos(h)
    x,y,z=p[0],p[1]-ep*np.tan(h),0.
    step=[];angles=[];heights=[]
    for i,cur in enumerate(c):
        # Solve intersections by the vertex cap sag. Use ray direction cosines
        # as the independent state. Snell preserves the tangential optical momentum.
        a=nz-cur*(x*nx+y*ny+z*nz)
        g=cur*(x*x+y*y+z*z)-2*z
        disc=a*a-cur*g
        require(disc.min()>0.,'no real intersection '+str(i))
        t=g/(a+np.sqrt(disc)) if cur==0. else np.where(a<0.,(a-np.sqrt(disc))/cur,g/(a+np.sqrt(disc)))
        if i>0:step.append(nz*t)
        x=x+nx*t;y=y+ny*t;z=z+nz*t
        heights.append(np.hypot(x,y).max())
        mx,my,mz=-x*cur,-y*cur,1.-z*cur
        cosa=nx*mx+ny*my+nz*mz
        require(min(mz.min(),cosa.min())>0.,'cap failure '+str(i))
        eta=n[i,k]/n[i+1,k]
        tx=eta*(nx-cosa*mx);ty=eta*(ny-cosa*my);tz=eta*(nz-cosa*mz)
        ct2=1.-tx*tx-ty*ty-tz*tz
        require(ct2.min()>0.,'total reflection '+str(i))
        cost=np.sqrt(ct2)
        nx=tx+cost*mx;ny=ty+cost*my;nz=tz+cost*mz
        require(nz.min()>0.,'negative direction '+str(i))
        angles.append(min(cosa.min(),cost.min(),nz.min()))
        z=z-d[i]
    step.append(-z);t=-z/nz
    return np.stack([x+t*nx,y+t*ny],axis=-1),np.array(step),heights,min(angles)

def audit(v):
    c,d,n,f,b,ep=data(v)
    p,h,k=rays()
    hit,distances,heights,cos=propagate(c,d,n,ep,p,h,k)
    X=hit[:-6].reshape((3,3,710,2))
    chief=X[:,:,-1:]
    rms2=np.mean(np.sum((X[:,:,:-1]-chief)**2,axis=-1))
    edge=distances[:,-6:].min(axis=1)
    axis=(d if v['free'] else d[:-1])
    terms=dict(rms2=rms2,dropped_x10=0.,edge=np.sum(np.minimum(edge-.25,0.)**2),
                  axis=np.sum(np.minimum(axis-.1,0.)**2),working=min(d[-1]-3.,0.)**2,efl=(f-v['f'])**2)
    center=X[:,:,:-1].mean(axis=(1,2))
    poly=np.sqrt(((X[:,:,:-1]-center[:,None,None,:])**2).sum(-1).mean(axis=(1,2)))*1000.
    return dict(terms=terms,F=sum(terms.values()),efl=f,bfl=b,ep=ep,sensor=d.sum(),min_cos=cos,
           min_step=distances.min(),edge=edge,max_heights=heights,poly_um=poly,chief_mm=chief[:,:,0,1],
           ntrace=len(k))

def compare(v,official):
    require(all(v[k]==official[k]for k in ('q','ids','free','f')),'source mismatch')
    try:
        x=audit(v)
        dt={k:x['terms'][k]-official['terms'][k]for k in CNAMES}
        return dict(**x,delta=x['F']-official['F'],difference=dt,efl_delta=x['efl']-official['efl'],
                  sensor_delta=x['sensor']-official['sensor'],ep_delta=x['ep']-official['epl'])
    except ArithmeticError as ex:return dict(issue=str(ex))

def test():
    root=DATA/'LD01b';guard=Guard(root)
    data={}
    for n in ['LD00s','LD00p','LD01','DG15','DG31','DG34']:
        for i,(name,q)in enumerate(read(DATA/n/'candidates.json').items()):
            key=n+'_'+name;f=read(DATA/n/'author'/(name+'.json'))
            r=compare(q,f)
            data[key]=r
            if 'issue' not in r:
                require(max(abs(d)for d in r['difference'].values())<1.e-8*max(1.,f['F']),'terms '+key)
            guard.tick(0,1)
    save(root/'comparison.json',data)
    print('rows',len(data),'failed',[(k,v['issue'])for k,v in data.items()if 'issue'in v],
          'max error',max(abs(t['delta']) for t in data.values()if 'delta'in t))
if __name__=='__main__':test()

