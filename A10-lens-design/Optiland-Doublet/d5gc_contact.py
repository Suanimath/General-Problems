"""True three-spherical-interface alternative for the BPH5 pair only.
For each d-line frame, compare joining the air pair by retaining both
isolated lens powers to joining by retaining both exterior curvatures.
The contact ray kernel changes directly from glass n to glass m and
has no artificial refraction into an infinitesimal air layer.
"""
from d5gc_aim import origin,catalogue,materialize,pivot,geo,physical_rows
from d4_native import G,names,nodes
from d5gc_chart import *
from base import lib,NC
import ctypes as ct
import audit,os
SLOTS=[15,5,6,8,16]
STEPS=[(3,4,24,300.),(5,6,20,1500.),(7,9,15,8000.)]
SCALE=np.array([.32,.5,1.7,.8,.5,.6])
COORD=np.array([0,1,3,5,6,8])
def contact(params,L,f=100.99999):
    p,q,A,D=params
    K=pivot(*params);p,q,b,u,a,v,e,k=K
    n,m=L[:,:,1].T
    P=(b-1.)*(m-1.);Q=(1.-u)*(n-1.)
    x=(Q*e-P*k)/(P*u+Q*b)
    z,c4,H,fc,rows=physical_rows(K,x,-x,L,f,A)
    err=np.maximum(abs(z[:,1]-z[:,2]),
        np.max(abs(np.asarray(H)-np.stack([A,1.-A*D,-np.ones(len(D)),D])),0))
    z[:,2]=z[:,1]
    return z,c4,fc,err
def joined(z,L):
    f=100.+z[:,8]
    n,m=L[:,:,1].T
    p=(1.-n)*.01*z[:,1];q=(m-1.)*.01*z[:,2];g=z[:,4]*10.
    K=p+q-g*p*q
    out=z.copy()
    out[:,1]=out[:,2]=100.*K/(m-n)
    out[:,3]+=n*g*q/K/10.;out[:,5]+=m*g*p/K/10.;out[:,4]=0.
    regular=existing(out,L)[3];old=existing(z,L)[3]
    error=np.max(abs(np.asarray(regular)-np.asarray(old)),0)
    return out,error
def nearby(z):
    ok=np.all(np.isfinite(z),1)&(np.min(z[:,[3,5]],1)>=.2)&(np.max(z[:,[3,5]],1)<60.)
    return ok&(np.max(abs(z[:,:3]),1)<14.)
def candidates(t,size,seed):
    params=catalogue(t,size,seed,'regular')
    z,m,count=materialize(t,params,'FC')
    ix=m[:,0].astype(int);K=tuple(v[ix]for v in params)
    L=np.broadcast_to(t['L'],(len(z),2,3))
    with np.errstate(all='ignore'):
        a,c4,fc,e=contact(K,L)
        b,h=joined(z,L)
    good=np.flatnonzero(nearby(a)&nearby(b)&(e<1.e-8)&(h<1.e-8)&(abs(c4)<16.))
    good=good[np.unique(ix[good],return_index=True)[1]]
    before=a[good];other=b[good];ids=ix[good]
    err=np.column_stack([e[good],h[good]])
    return before,other,ids,err,c4[good],m[good,11]
def native(z,L,slot,n,m,penalty,eps=1.e-6,full=False):
    # Use the existing CPU lens kernel and full-period d4 edge points.
    p=nodes(n,m,full);u=np.ascontiguousarray(z,float);L=np.ascontiguousarray(L,float)
    v=np.empty(len(p)*18+NC,float);info=np.zeros(16)
    r=lib().calc(u.ctypes.data,L.ctypes.data,p.ctypes.data,len(p),slot,
        30 if full else 12,v.ctypes.data,info.ctypes.data,eps)
    if r!=len(v)or not np.all(np.isfinite(v)):
        return np.full(len(v),1.e6),info,1.e12,1.e12
    v[:-NC]*=50.
    cost=v[:-NC]@v[:-NC];err=max(v[-NC:])
    v[-NC:]=np.maximum(0.,v[-NC:])*penalty
    return v,info,cost,err
def opt(x,L,slot):
    x=x.copy();log=[]
    for n,m,k,w in STEPS:
        damp=.002;h=3.e-7;acc=0
        for _ in range(k):
            y=native(x,L,slot,n,m,w)[0]
            J=np.empty((len(y),6))
            for j,col in enumerate(COORD):
                z=x.copy();z[col]+=h*SCALE[j];z[2]=z[1]
                J[:,j]=(native(z,L,slot,n,m,w)[0]-y)/h
            A=J.T@J
            d=-np.linalg.solve(A+np.diag((.002+np.diag(A))*damp),J.T@y)
            z=x.copy();z[COORD]+=d*SCALE/max(1.,abs(d).max())
            z[2]=z[1];z[8]=np.clip(z[8],-.99999,.99999)
            z[[3,5]]=np.maximum(.200001,z[[3,5]])
            if slot==15:z[0]=max(z[0],0.)
            trial=native(z,L,slot,n,m,w)[0]
            if trial@trial<y@y:
                x=z;damp=max(damp*.25,1.e-11);acc+=1
            else:damp=min(12.*damp,1.e6)
        y,b,c,e=native(x,L,slot,n,m,w)
        log.append([c,e,y@y,acc,8*k+1])
    return x,log
def independent(z,L,slot,n=16,m=64):
    frame,x,y,M,petz=existing(z[None],L[None])
    from d5gc_chart import restore
    f=100.+z[8]
    r=restore(frame,x,y,*L[None,:,1].T)
    c=np.array([r[j][0]/f for j in (0,1,3)])
    dist=[z[3]*10,z[5]*10,f*M[0][0]+z[6]*.1]
    start=1 if slot==15 else 0
    surface=[dict(radius_mm=1./v if v else None,thickness_after_mm=u,clear_radius_mm=1.e4)for v,u in zip(c,dist)]
    if slot==15:surface.insert(0,dict(radius_mm=None,thickness_after_mm=0.,clear_radius_mm=1.e4))
    if slot==16:
        surface[-1]['thickness_after_mm']=0.
        surface.append(dict(radius_mm=None,thickness_after_mm=dist[-1],clear_radius_mm=1.e4))
    idx={15:0,5:0,6:1,8:2,16:3}[slot]
    geometry=[dict(front_surface=start+j,refractive_indices_FdC=L[j])for j in range(2)]
    sys0=audit.System(dict(prescription=dict(stop_surface=idx,stop_radius_mm=6.25,surfaces=surface),
                           geometry=dict(elements=geometry)))
    sys0.radius=6.25*abs(sys0.stop[1][0])
    fields=[sys0.field(t,n,m)for t in (0.,1.5,3.)]
    return audit.score(fields),min(v['min_travel_mm']for v in fields)
def run(tag='d5gc_bond',size='8192',seed='21781',pilot='40',quota='2'):
    assert os.getenv('DEVICE_RMS')!='gpu' and tag.startswith('d5gc_')
    tic=time.process_time()
    out=[];rows=[];targets=[];q=int(quota)
    folder=Path('runs/'+tag+'_parts');folder.mkdir(exist_ok=True)
    cfg=dict(size=int(size),seed=int(seed),pilot=int(pilot),quota=q,steps=STEPS,
         kernel=hashlib.sha256(Path('model.so').read_bytes()).hexdigest(),code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for order in (0,1):
        t=origin(order);a,b,ids,err,c,d=candidates(t,int(size),int(seed))
        print('common frames',order,len(a),flush=True)
        for slot in SLOTS:
            use=np.arange(len(a))
            if slot==15:use=use[(a[use,0]>=0.)&(b[use,0]>=0.)]
            if slot==16:use=use[(c[use]<=0.)&(d[use]<=0.)]
            use=use[:int(pilot)]
            if len(use)<q:continue
            file=folder/('arm%d_%d.npz'%(order,slot))
            if not file.exists():
                ranked=np.asarray([[np.dot(v,v)for j in use for v in [native(z[j],t['L'],slot,2,4,500.)[0]]]
                        for z in (a,b)])
                frac=np.argsort(np.minimum(*ranked),kind='stable')[:q]
                idx=use[frac]
                Z=[];data=[]
                for j in idx:
                    for z in (a,b):
                        x,h=opt(z[j],t['L'],slot);Z.append(x);data.append(h)
                tmp=file.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,z=Z,log=data,index=idx,trial=ranked,cfg=json.dumps(cfg))
                tmp.replace(file)
            u=np.load(file)
            assert str(u['cfg'])==json.dumps(cfg)
            selected=u['index']
            for r,z in enumerate(u['z']):
                v,meta,cost,slack=native(z,t['L'],slot,16,64,100.,0.,True)
                dense=native(z,t['L'],slot,32,128,100.,0.,True)
                score,walk=(None,None)
                if cost<.5:
                    try:score,walk=independent(z,t['L'],slot)
                    except ValueError:pass
                mode=r%2;j=selected[r//2]
                assert z[1]==z[2]and z[4]==0.
                row=dict(row=len(rows),order=order,slot=slot,mode=['power','exterior'][mode],origin=int(ids[j]),
                    abcderr=err[j,mode],proposal_count=len(use),calls=int(u['log'][r,:,4].sum()),
                    score=cost,dense=dense[2],residual=max(slack,dense[3]),independent=score,min_travel=walk)
                rows.append(row);out.append((z,t['i'],slot));targets.append((a,b)[mode][j])
            print('contact',order,slot,min(r['dense']for r in rows if r['order']==order and r['slot']==slot),flush=True)
    path=Path('models/'+tag+'.npz')
    z,i,s=map(np.asarray,zip(*out));np.savez_compressed(path,z=z,I=i,s=s,initial=targets)
    report=dict(**cfg,calls=sum(r['calls']for r in rows),rows=rows,elapsed=time.process_time()-tic,
        digest=hashlib.sha256(path.read_bytes()).hexdigest())
    Path('runs/'+tag+'.json').write_text(json.dumps(report,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
