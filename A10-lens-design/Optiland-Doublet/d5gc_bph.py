"""BPH5 + D-ZPK1A-25 only. Vary four d-matrix parameters, recover
remaining two thickness coordinates by the exact two-row spectral quintic.
No calls to the judge. Every saved candidate is a physical glass pair.
"""
import os
from d5gc_seeds import *
import d5gc_focus as f0
KEY='r3fit90172'
SPECTRA={'FC':[1.,0.,-1.],'GC':[1.,0.,-1.],'Fd':[1.,-1.,0.],
         'Cd':[0.,-1.,1.],'second':[1.,-2.,1.],'tiltF':[1.,-.5,-.5],
         'tiltC':[.5,.5,-1.],'blend':[1.,0.,-1.],'second10':[1.,-2.,1.]}
POLICY=['ratio','parity','dual','FC','GC','Fd','Cd','second','tiltF','tiltC']
def aim_rows(t,method):
    w=np.array(SPECTRA[method])
    z=w@t['rows']
    coeff={'FC':0.,'second10':.1,'blend':.5}.get(method,1.)
    shift=np.asarray(t['transfer'][1.]['change'][:4]).reshape(2,2)
    return w,z+coeff*shift@w[[0,2]]
def from_five(t,K,L,method):
    p,q,b,u,g0=K
    Z=(u-p)/q+t['Z']-t['M'][0]
    w,z=aim_rows(t,method)
    P=polys(K,L,Z,z,w)
    row,j,X,Y=roots5(P,-6.,6.)
    if not len(row):return row,j,X,Y,np.empty(0)
    R=tuple(k[row]for k in K)
    W=L[row];n,m=W[:,:,1].T
    spec=[focus(frame(R,X,Y,n,m,W[:,0,k],W[:,1,k]),Z[row])for k in range(3)]
    err=np.max(abs(np.einsum('j,jkr->kr',w,spec)-z[:,None]),axis=0)
    return row,j,X,Y,err
def fixed_case(t):
    K=tuple(np.array([v]) for v in t['frame']);L=t['L'][None];s={}
    for method in SPECTRA:
        _,j,X,Y,err=from_five(t,K,L,method)
        R=tuple(np.full(len(X),v)for v in t['frame'])
        W=np.repeat(L,len(X),axis=0)
        z,fc,A,c4=physical(R,X,Y,W,t['f'])
        detail=[]
        for k,v in enumerate(z):
            h=dict(root=int(j[k]),X=X[k],Y=Y[k],tgt=err[k],fc=fc[k],min_distance=min(v[3:6])*10,
                   shape=v.tolist(),shared_c4=c4[k],distance=float(np.linalg.norm(v[:6]-t['x'][:6])))
            if min(v[3:6])>0.:
                slot=10 if v[0]>=0. else 0
                try:
                    r,a,aux=trace(v,t['i'],slot,16,64,full=True)
                    h.update(score=r@r,slack=min(a),slot=slot)
                except ArithmeticError:pass
            detail.append(h)
        s[method]=dict(w=aim_rows(t,method)[0].tolist(),target=aim_rows(t,method)[1].tolist(),roots=detail)
    return s
def precheck(tag='d5gc_bph0'):
    t=target_rec(KEY)
    assert t['s']==10
    names0=[names[i]for i in t['i']]
    assert 'BPH5'in str(names0[0]) and 'D-ZPK1A-25'in str(names0[1])
    limit=json.loads(Path('models/d5_bestApex.report.json').read_bytes())['score']*1200.
    front=f0.evaluate(KEY,limit);dense=f0.evaluate(KEY,limit,32,128)
    with np.errstate(all='ignore'):rows=fixed_case(t)
    report=dict(key=KEY,names=names0,limit=limit,normal=front,dense=dense,
         frames=t['frame'].tolist(),base=[t['X'],t['Y']],same_matrix=rows)
    print('BPH5',names0,front,flush=True)
    for j,u in rows.items():
        print(j,len(u['roots']),[(v['score'],v['slack'])for v in u['roots']if 'score'in v],flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(report,indent=2)+'\n')
def frames(t,size,seed):
    # Positive b,u chart. Variation is joint in both powers and both
    # hidden principal distances. Reference matrix excluded on purpose.
    rng=np.random.default_rng(seed)
    scales=np.array([.004,.015,.05,.16,.35,.68])
    level=np.arange(size)%len(scales)
    z=rng.normal(size=(size,4))*scales[level,None]
    y=t['frame'][:4]*np.exp(np.clip(z,-1.7,1.7))
    p,q,b,u=y.T;g0=1/(p*b)+1/(q*u)-1/(p*q)
    return (p,q,b,u,g0),level
def roots(t,K,L,method):
    if method in SPECTRA:return from_five(t,K,L,method)
    n=len(L);i=np.arange(n);j=np.zeros(n,int)
    if method=='ratio':
        w=K[4]/t['frame'][4];X=w*t['X'];Y=w*t['Y']
    elif method in ('parity','dual'):
        left,right,_=parity(K,*L[:,:,1].T,t['g'],t['P'].sum())
        use=(abs(left[0]-t['X'])<=abs(right[0]-t['X']))==(method=='parity')
        j=use.astype(int);X=np.where(use,left[0],right[0]);Y=np.where(use,left[1],right[1])
    else:raise ValueError(method)
    return i,j,X,Y,np.zeros(n)
def choose(t,K,level,method,cap=64,slot='front',pilot=768,dd=0.):
    n=len(level);L=np.broadcast_to(t['L'],(n,2,3));f=min(100.99999,t['f'])
    with np.errstate(all='ignore'):
        row,j,X,Y,err=roots(t,K,L,method)
        R=tuple(k[row]for k in K);W=L[row];z,fc,A,c4=physical(R,X,Y,W,f)
        delta=np.max(abs((z[:,:6]-t['x'][:6])/[.3,.3,.3,.7,.1,.5]),1)
        s=np.where(z[:,0]>=0.,10,0)if slot=='front'else np.full(len(row),int(slot))
        valid=(err<1.e-7)&(abs(fc)<10.)&(A>.45)&(A<3.8)
        valid&=np.all(np.isfinite(z),1)&np.isfinite(c4)&(np.max(abs(z[:,:3]),1)<16.)&(abs(c4)<18.)
        valid&=(np.min(z[:,[3,5]],1)>=.2)&(z[:,4]>=0.)&(np.max(z[:,3:6],1)<45.)&(delta>dd)
        if slot=='10':valid&=(z[:,0]>=0.)
        v=np.flatnonzero(valid)
        # Equalize actual pre-ranking traces where enough real roots are present.
        if pilot>0:v=v[:pilot]
    h=z[v].copy(order='C');i=np.repeat(t['i'][None],len(v),axis=0)
    S=np.ascontiguousarray(s[v],np.int32)
    r=assess0(h,i,S,2,4)
    keep=np.flatnonzero(np.isfinite(r).all(1)&(r[:,0]<1.e8))
    stats=[n,len(row),int(valid.sum()),len(v),len(keep),
           int(sum(r[keep,2]>=-1.e-10)),int(sum(r[keep,0]<.005)),int(sum(delta[v[keep]]>.5))]
    order=keep[np.argsort(r[keep,0],kind='stable')]
    meta=np.column_stack([row,j,X,Y,A,fc,c4,err,level[row],delta])[v]
    if len(order)>cap:
        # Preserve alternative branches, including non-local ones.
        shape=h[order,:6]-t['x'][:6]
        cells=np.floor(shape/[.025,.035,.04,.08,.04,.1]).astype(int)
        k=np.sort(np.unique(cells,axis=0,return_index=True)[1])
        ii=np.unique(np.r_[np.arange(cap//4),k[:cap//2],
             np.flatnonzero(delta[v[order]]>.5)[:cap//4]])
        if len(ii)<cap:ii=np.unique(np.r_[ii,np.setdiff1d(np.arange(len(order)),ii)[:cap-len(ii)]])
        order=order[ii[:cap]]
    return tuple(q[order]for q in (h,i,S,r,meta)),stats

def sweep(tag='d5gc_bphA',size='16384',seed='84731',cap='32',slot='front',pilot='512',dd='0',arms='-'):
    assert tag.startswith('d5gc_') and os.getenv('DEVICE_RMS')!='gpu'
    seq=POLICY if arms=='-'else arms.split(',')
    tic=time.process_time();t=target_rec(KEY);K,level=frames(t,int(size),int(seed))
    post=[];out=[]
    cfg=dict(size=int(size),seed=int(seed),cap=int(cap),slot=slot,pilot=int(pilot),min_delta=float(dd),
        methods=seq,frame_digest=hashlib.sha256(np.array(K).tobytes()).hexdigest(),
        version=hashlib.sha256(Path(__file__).read_bytes()+Path('d5gc_chart.py').read_bytes()).hexdigest())
    folder=Path('runs/'+tag+'_parts');folder.mkdir(exist_ok=True)
    for k,method in enumerate(seq):
        store=folder/('part%03d.npz'%k)
        if store.exists():
            with np.load(store)as a:
                assert json.loads(str(a['cfg']))==cfg
                h=tuple(a[s]for s in ('z','I','s','R','meta'));stats=a['stats'].tolist();duration=float(a['elapsed'])
        else:
            tick=time.process_time()
            h,stats=choose(t,K,level,method,int(cap),slot,int(pilot),float(dd));duration=time.process_time()-tick
            tmp=store.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,z=h[0],I=h[1],s=h[2],R=h[3],meta=h[4],cfg=json.dumps(cfg),stats=stats,elapsed=duration)
            tmp.replace(store)
        y,i,s,r,m=h
        entry=dict(group=k,mode=method,key=KEY,kept=len(i),counts=stats,
            best=float(r[0,0])if len(i)else None,elapsed=duration,slots=np.unique(s).tolist())
        post.append((*h,np.full(len(i),k,int)));out.append(entry)
        print(tag,method,stats,len(i),entry['best'],round(time.process_time()-tic,2),flush=True)
    z,i,s,r,meta,g=map(np.concatenate,zip(*post))
    path=Path('models/'+tag+'.npz');tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,z=z,I=i,s=s,R=r,group=g,meta=meta);tmp.replace(path)
    hist=dict(**cfg,device='CPU',columns=['frames','roots','broad','evaluated','traced','candidate_slack','below_005','far'],
        metadata=['frame','root','X','Y','A','fc','c4','equation_error','level','delta'],
        runs=out,total=len(z),elapsed=sum(v['elapsed']for v in out),digest=hashlib.sha256(path.read_bytes()).hexdigest())
    Path('runs/'+tag+'.json').write_text(json.dumps(hist,indent=2)+'\n')
def work():
    if not Path('runs/d5gc_bph0.json').exists():precheck()
    if not Path('runs/d5gc_bphA.json').exists():sweep()
    if not Path('runs/d5gc_bphFit.json').exists():
        import d5gc_run
        d5gc_run.equal('d5gc_bphA','d5gc_bphFit','16')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
