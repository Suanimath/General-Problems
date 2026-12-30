"""Regular chart challenge on the exact BPH5/D-ZPK1A-25 pair, both
orders, front/back and internal stops. All detector shifts are common.
Search calls are equalized at each integration grid inclusive of the
additional stop variable on the internal-air-plane arm.
"""
from d5gc_regular import *
from d5_chordcam import fitcpu,host,nodes,cpusource
SLOTS=[10,0,1,4,2,3,11]
ANCHORS=[KEY,'r2reverse']
def context(order):
    t=target_rec(ANCHORS[order])
    pair=target_rec(KEY)['i'].copy()
    if order:pair=pair[::-1].copy()
    t.update(i=pair,L=G[pair])
    return t
def catalogue(t,size,seed,zone):
    rng=np.random.default_rng(seed);A,B,C,D=t['M'];p,q,b,u,base=t['frame']
    j=np.arange(size)
    sd=np.array([.01,.05,.13,.27,.47,.8])[j%6]
    r,s,h,d=rng.normal(size=(4,size))*sd
    r=p*np.exp(np.clip(r,-1.8,1.6));s=q*np.exp(np.clip(s,-1.8,1.6))
    h=A+.9*h;d=D+1.8*d
    if zone=='fold':
        e=rng.uniform(-1.,1.,size)*np.power(10.,rng.uniform(-13.,-.8,size));e[j%13==0]=0.
        if q>0.:
            # u=(q A+p) is driven through zero, where Y=k/u fails.
            h=(e-r)/s
        else:
            # b=(p D+q) is driven through zero, where X=e/b fails.
            d=(e-s)/r
    elif zone=='wide':
        Amax=2.8
        x=np.exp(rng.uniform(-1.4,1.7,size));y=np.exp(rng.uniform(-1.4,1.7,size))
        r=x*np.sign(p);s=y*np.sign(q)
        h=np.exp(rng.uniform(np.log(.59),np.log(Amax),size))
        d=rng.uniform(-3.,3.,size)
    elif zone=='expanded':
        h=1.+np.exp(rng.uniform(-5.,.8,size))
        d=D+rng.uniform(-.9,.9,size)
    elif zone!='regular':raise KeyError(zone)
    return (r,s,h,d)
def convert(K,x,y,L,f):
    c=geo(K,x,y,*L[:,:,1].T)
    a,b,c3,c4,t,g,k=c
    f=np.full(len(x),f)
    z=np.column_stack([100*a/f,100*b/f,100*c3/f,t*f/10,g*f/10,k*f/10,f*0,f*0+.5,f-100])
    return z,c4,c
def physical_rows(K,x,y,L,f,depth):
    z,c4,c=convert(K,x,y,L,f)
    direct=[raymap(*c,L[:,0,j],L[:,1,j])[0]for j in range(3)]
    fc=f*(direct[2][0]/direct[2][2]-direct[0][0]/direct[0][2])
    rows=np.array([focus(M,depth)for M in direct])
    return z,c4,direct[1],fc,rows
def materialize(t,params,method='FC',side='both',span=8.,target=None):
    p,q,A,D=params;K=pivot(*params);M=len(p);L=np.broadcast_to(t['L'],(M,2,3))
    Z=A+t['Z']-t['M'][0];f=100.99999
    if target is None:
        w,d=aim_rows(t,method);wy=w
    else:w,wy,d=target
    eq=equations(K,L,Z,w,d,wy)
    samples=[]
    with np.errstate(all='ignore'):
        for dr in (('direct','reverse')if side=='both'else (side,)):
            samples.append(recover(eq,dr,span=span))
        i,j,x,y,angle=map(np.concatenate,zip(*samples));count=len(i)
        keep=np.flatnonzero((A[i]>.45)&(A[i]<3.5)&np.isfinite(x+y)&(x+y>=0.)&
             (K[6][i]-K[2][i]*x>0.)&(K[7][i]-K[3][i]*y>0.))
        i=i[keep];x=x[keep];y=y[keep];j=j[keep];angle=angle[keep]
        R=tuple(k[i]for k in K)
        z,c4,Md,fc,G0=physical_rows(R,x,y,L[i],f,Z[i])
        az=np.einsum('j,ji->i',w,G0[:,0]);lat=np.einsum('j,ji->i',wy,G0[:,1])
        err=np.maximum(abs(az-d[0]),abs(lat-d[1]))
        fidelity=np.max(abs(np.array(Md)-np.array([A[i],1.-A[i]*D[i],0.*A[i]-1.,D[i]])),axis=0)
        ok=(err<1.e-7)&(fidelity<1.e-7)&np.all(np.isfinite(z),1)&np.isfinite(angle)&(abs(fc)<4.)
        ok&=(np.max(abs(z[:,:3]),1)<20.)&(abs(c4)<22.)&(np.min(z[:,[3,5]],1)>=.2)
        ok&=(np.max(z[:,3:6],1)<50.)&(abs(A[i])>0.)
        k=np.flatnonzero(ok)
        meta=np.column_stack([i,j,x,y,A[i],D[i],p[i],q[i],K[2][i],K[3][i],fc,c4,angle,err,fidelity])
        idx=np.sort(np.unique(np.round(np.column_stack([i[k],x[k],y[k]]),8),axis=0,return_index=True)[1])
        v=k[idx]
        return z[v],meta[v],[len(p),count,len(keep),len(k),len(v),int(sum(abs(fc[v])<.1))]
def stop_probe(t,z,m,slot,cap=20,pilot=192,merit='plain'):
    k=np.arange(len(z))
    if slot==10:k=k[z[:,0]>=0.]
    if slot==11:k=k[m[:,11]<=0.]
    if merit=='singular':k=k[np.argsort(m[k,12],kind='stable')]
    if merit=='fc':k=k[np.argsort(abs(m[k,10]),kind='stable')]
    k=k[:pilot]
    a=z[k].copy(order='C');b=m[k].copy()
    if slot==4:a[:,7]=np.array([.015,.25,.5,.75,.985])[np.arange(len(a))%5]
    i=np.repeat(t['i'][None],len(a),axis=0);s=np.full(len(a),slot,np.int32)
    y=assess0(a,i,s,2,4)
    ok=np.flatnonzero(np.isfinite(y).all(1)&(y[:,0]<1.e8))
    order=ok[np.argsort(y[ok,0],kind='stable')]
    keep=order[:cap]
    stats=[len(a),len(ok),int(sum(y[ok,2]>=-1.e-10)),int(sum(y[ok,0]<.005))]
    return tuple(q[keep]for q in (a,i,s,y,b)),stats

def store(tag,rec,rows,meta):
    path=Path('models/'+tag+'.npz');tmp=path.with_suffix('.tmp.npz')
    z,i,s,y,m,g=map(np.concatenate,zip(*rows))
    np.savez_compressed(tmp,z=z,I=i,s=s,R=y,meta=m,group=g);tmp.replace(path)
    desc=dict(**meta,device='CPU',precision='FP64',total=len(i),digest=hashlib.sha256(path.read_bytes()).hexdigest(),
      columns=['frame','returned','positive','regular','unique','actual_fc','evaluations','traced','prelim_slack','below_.005'],
      metadata=['frame','root','x','y','A','D','p','q','b','u','fc','c4','jacobian_sine','equations_error','matrix_error'],runs=rec)
    save=Path('runs/'+tag+'.json');tmp=save.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(desc,indent=1)+'\n');tmp.replace(save)
def sweep(tag='d5gc_orderA',size='16384',seed='83724',pilot='160',cap='16',
          spec='regular:FC:plain,fold:FC:plain,regular:GC:singular',slots='10,0,1,4,2,3,11'):
    assert host and tag.startswith('d5gc_')
    post=[];hist=[]
    cfg=dict(seed=int(seed),size=int(size),pilot=int(pilot),cap=int(cap),spec=spec,slots=slots,
       source_digest=hashlib.sha256(Path(__file__).read_bytes()+Path('d5gc_regular.py').read_bytes()).hexdigest())
    for order in (0,1):
        t=context(order)
        for j,v in enumerate(spec.split(',')):
            zone,method,sort=v.split(':');tic=time.process_time()
            K=catalogue(t,int(size),int(seed),zone)
            x,m,c=materialize(t,K,method)
            for slot in map(int,slots.split(',')):
                sub,q=stop_probe(t,x,m,slot,int(cap),int(pilot),sort)
                num=len(sub[0]);k=len(post)
                record=dict(group=k,mode=v,key=KEY,order=order,slot=slot,kept=num,counts=c+q,
                    best=float(sub[3][0,0])if num else None,
                    min_sine=float(sub[4][:,12].min())if num else None)
                hist.append(record);post.append((*sub,np.full(num,k,int)))
            print(tag,order,v,c,[(r['slot'],r['kept'],r['best'])for r in hist if r['mode']==v and r['order']==order],
                round(time.process_time()-tic,2),flush=True)
    store(tag,hist,post,cfg)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
