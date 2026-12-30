"""Generate structural doublet starts with exact d ABCD and true F/d/C.
Every arm uses the same candidate catalogue and aimed scoring routine.
A conditional proxy may propose a material but never counts as a score.
"""
from d5gc_chart import *
from d5gc_target import transfer,KEYS
from d4_native import G,V,unique,names,load,trace
from d5_jump import assess0,pairs
import os

arms=('static','dline','iso','iso_flip','parity','dual','FC','GC','GClock','GCsecondary','GCpower')
def sample(seed,size,include='mixed'):
    rng=np.random.default_rng(int(seed));size=int(size)
    a=np.asarray(unique)[np.argsort(V[unique])]
    rows=[]
    if include=='all':
        p=pairs(1)
    else:
        # Full candidate list independent of the optical arm.
        par=KEYS[:4] if include not in ('uniform','new') else []
        for key in par:
            _,i,_=load(key)
            rows.extend([np.column_stack([np.full(len(a),i[0]),a]),np.column_stack([a,np.full(len(a),i[1])])])
        if include in ('mixed','new'):
            lo=a[(G[a,1]>=1.47)&(G[a,1]<=1.83)&(V[a]>=34.)&(V[a]<54.)]
            hi=a[(G[a,1]>=1.45)&(G[a,1]<=1.75)&(V[a]>=54.)&(V[a]<88.)]
            rows.append(np.column_stack([rng.choice(lo,size),rng.choice(hi,size)]))
        p=np.column_stack([rng.choice(a,size),rng.choice(a,size)])
        rev=V[p[:,0]]>V[p[:,1]];p[rev]=p[rev,::-1]
        rows.append(p)
        p=np.unique(np.vstack(rows),axis=0)
    mask=V[p[:,0]]<V[p[:,1]]
    for key in KEYS[:1]:
        mask&=np.any(p!=load(key)[1][None],axis=1)
    if include=='new':
        old={tuple(load(k.stem)[1])for k in Path('models').glob('r3fit90*.json')if '.'not in k.stem}
        mask&=np.array([tuple(r)not in old for r in p])
    return np.ascontiguousarray(p[mask],np.int32)
def target_rec(key,pen=(1.,16.,.25)):
    if isinstance(key,dict):return key
    t=key_data(key);K=t['frame'];Z=t['Z']
    f0=t['f'];X=t['X'];Y=t['Y'];n,m=t['L'][:,1]
    A=[]
    for k in (0,1,2):
        M=frame(K,X,Y,n,m,*t['L'][:,k])
        A.append(focus(M,Z))
    y,G,C=transfer(key,8,24,pen=pen)
    t['transfer']=y;t['rows']=np.array(A)
    t['key']=key
    t['G']=G;t['C']=C
    return t
def aim(t,level,secondary=False):
    w=np.array([1.,-2.,1.])if secondary else np.array([1.,0.,-1.])
    d=w@t['rows']
    if level:
        b=t['transfer'][level]
        d+=b['secondary']if secondary else b['FC']
    return d,w
def dline(t,L,variant):
    K=t['frame'];A,B,C,D=t['M']
    if variant in ('GCpower','GCequal'):
        V0=V[t['i']]
        s=(L[:,:,1]-1.)/(L[:,:,0]-L[:,:,2])
        v=(s[:,0]/s[:,1])/(V0[0]/V0[1])
        p=K[0]*np.power(v,.075 if variant=='GCpower' else .20)
        q=K[1]*np.power(v,-.025 if variant=='GCpower' else -.06)
        return fixed(p,q,A,D)
    return tuple(np.full(len(L),v) for v in K)
def iso(t,L,which='iso'):
    n,m=L[:,:,1].T;N,M=t['L'][:,1]
    p,q,b,u,g0=t['frame'];P,Q=t['P'];X=t['X'];Y=t['Y']
    t1=X*b*N;t2=Y*u*M
    a=(1.-X*b*p)/b
    v=(1.-Y*u*q)/u
    f=isolated(p,P,t1,n);r=isolated(q,Q,t2,m)
    j=int(a<b);k=int(u<v)
    if which=='iso_flip':k=1-k
    if which=='iso_front':j=1-j
    c1,c2=f[j];c3,c4=r[k]
    h=1.-t1*(n-1.)*c1/n;ell=1.+t2*(m-1.)*c4/m
    g=(q*h+p*ell-1.)/(p*q)
    K,X,Y,L1,H=extract((c1,c2,c3,c4),t1,g,t2,n,m)
    return K,X,Y
def methods(t,L,method):
    n,m=L[:,:,1].T;rows=np.arange(len(L));j=np.zeros(len(L),int)
    K=dline(t,L,method);p,q,b,u,g0=K
    X0=t['X'];Y0=t['Y'];f=min(100.99999,t['f'])
    if method=='dline':
        X=np.full(len(L),X0);Y=np.full(len(L),Y0)
    elif method.startswith('iso'):
        K,X,Y=iso(t,L,method)
    elif method in ('parity','dual'):
        a,c,h=parity(K,n,m,t['g'],sum(t['P']))
        k=(abs(a[0]-X0)<abs(c[0]-X0))==(method=='parity')
        j=(~k).astype(int);X=np.where(k,a[0],c[0]);Y=np.where(k,a[1],c[1])
    elif method in ('FC','GC','GClock','GCsecondary','GCpower','GCequal','GCmild','GCblue','GCred'):
        pen={'FC':0.,'GClock':16.,'GCmild':.25}.get(method,1.)
        d,w=aim(t,pen,method=='GCsecondary')
        if method in ('GCblue','GCred'):
            J=0 if method=='GCblue' else 2
            w=np.eye(3)[J]-np.eye(3)[1]
            d=w@t['rows']+np.array(t['transfer'][pen]['change'])[[J//2,2+J//2]]
        P=polys(K,L,t['Z'],d,w)
        rows,j,X,Y=roots5(P,-3.,4.)
        K=tuple(k[rows]for k in K)
        vals=[frame(K,X,Y,n[rows],m[rows],L[rows,0,c],L[rows,1,c])for c in range(3)]
        err=np.max(abs(np.einsum('j,jkr->kr',w,[focus(v,t['Z'])for v in vals])-d[:,None]),axis=0)
        keep=np.isfinite(err)&(err<1.e-6)
        K=tuple(k[keep]for k in K);X=X[keep];Y=Y[keep];rows=rows[keep];j=j[keep]
    elif method=='static':
        Z=np.tile(t['x'],(len(L),1));Z[:,8]=f-100.
        K,X,Y,_,_=existing(Z,L)
    else: raise ValueError(method)
    return rows,j,X,Y,K
def screen(t,I,method,slot='front',audit_fc=False):
    L=G[I];f=min(100.99999,t['f'])
    with np.errstate(all='ignore'):
        ix,j,X,Y,K=methods(t,L,method)
        y,fc,A,c4=physical(K,X,Y,L[ix],f)
        k=np.isfinite(y).all(1)&np.isfinite(c4)&np.isfinite(fc)&np.isfinite(A)
        k&=(np.min(y[:,3:6],axis=1)>=-1.e-9)&(np.min(y[:,[3,5]],axis=1)>.12)
        k&=(np.max(y[:,3:6],axis=1)<120.)&(np.max(abs(y[:,:3]),axis=1)<23.)&(abs(c4)<22.)
        k&=(A>.4)&(A<4.)
        if audit_fc:k&=(abs(fc)<=.1)
        if slot=='tangent':k&=y[:,0]>=0.
        k&=np.all(np.isfinite(np.column_stack(K)),1)
        if slot=='front':s=np.where(y[:,0]>=0.,10,0)
        elif slot=='tangent':s=np.full(len(y),10)
        else:s=np.full(len(y),int(slot))
        if slot=='front' or slot=='tangent':
            k&=(abs(y[:,0])<16.)
        y[:,4]=np.maximum(y[:,4],0)
        keep=np.flatnonzero(k)
    y=y[keep];u=ix[keep];S=s[keep]
    vals=assess0(y.copy(order='C'),I[u],S,2,4)
    valid=np.isfinite(vals).all(1)&(vals[:,0]<1.e7)
    order=np.argsort(vals[:,0],kind='stable')
    meta=np.column_stack([ix[keep],j[keep],X[keep],Y[keep],A[keep],fc[keep],c4[keep]])
    sel=order[valid[order]]
    stats=[len(I),len(ix),len(keep),len(sel),len(np.unique(u[sel])),int(sum(valid&(vals[:,2]>=-1.e-9))),
              int(sum(valid&(abs(fc[keep])<=.1))),int(sum(valid&(vals[:,0]<.005)))]
    return (y[sel],I[u[sel]],S[sel],vals[sel],meta[sel]),stats

def compress(t,cap):
    if len(t[0])<=cap:return t
    ids=np.sort(np.unique(t[1],axis=0,return_index=True)[1])
    sel=ids[:cap]
    return tuple(y[sel]for y in t)
def run(tag='d5gc_seed',keys='d5_bestApex,r3fit90103,r3fit90172',methods_='default',
          count='4500',seed='74398',cap='64',include='mixed',slot='front',fc='0'):
    tic=time.monotonic()
    methods_seq=arms if methods_=='default'else methods_.split(',')
    cap=int(cap);I=sample(seed,count,include)
    post=[];out=[];known={tuple(load(k.stem)[1])for k in Path('models').glob('r3fit90*.json')if '.'not in k.stem}
    cfg=dict(keys=keys,methods=methods_,count=count,seed=seed,cap=cap,include=include,slot=slot,fc=fc,
             rows=len(I),catalog_digest=hashlib.sha256(I.tobytes()).hexdigest(),
             code=hashlib.sha256(Path(__file__).read_bytes()+Path('d5gc_target.py').read_bytes()+Path('d5gc_chart.py').read_bytes()).hexdigest())
    folder=Path('runs/'+tag+'_parts');folder.mkdir(exist_ok=True)
    for key in keys.split(','):
        t=target_rec(key)
        for method in methods_seq:
            group=len(post);store=folder/('part%03d.npz'%group)
            if store.exists():
                with np.load(store)as a:
                    assert json.loads(str(a['cfg']))==cfg
                    T=tuple(a[k]for k in ('z','I','s','R','meta'));stats=a['stats'].tolist()
            else:
                rows=[];stats=np.zeros(8,int)
                for start in range(0,len(I),16384):
                    v,z=screen(t,I[start:start+16384],method,slot,bool(int(fc)))
                    v[-1][:,0]+=start
                    stats+=z
                    rows.append(compress(v,cap))
                T=compress(tuple(np.concatenate([w for w in items])for items in zip(*rows)),cap*len(rows))
                rank=np.argsort(T[3][:,0],kind='stable')[:cap]
                T=tuple(w[rank]for w in T)
                tmp=store.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,z=T[0],I=T[1],s=T[2],R=T[3],meta=T[4],cfg=json.dumps(cfg),stats=stats)
                tmp.replace(store);stats=stats.tolist()
            y,i,s,V0,m=T
            entry=dict(group=group,key=key,mode=method,counts=stats,
                best=float(V0[0,0])if len(i)else None,kept=len(i),
                known=sum(tuple(j)in known for j in i),winner=[names[a]for a in i[0]]if len(i)else None)
            out.append(entry);post.append((*T,np.full(len(i),group,int)))
            print(tag,key,method,stats,len(i),entry['best'],entry['known'],round(time.monotonic()-tic,2),flush=True)
    z,i,s,r,meta,g=map(np.concatenate,zip(*post))
    path=Path('models/'+tag+'.npz')
    np.savez_compressed(path,z=z,I=i,s=s,R=r,group=g,meta=meta)
    hist=dict(**cfg,device='CPU',rows_col=['input','algebraic','broad','trace','unique','pre_feasible','pre_fc','below_.005'],
          runs=out,total=len(z),elapsed=time.monotonic()-tic,digest=hashlib.sha256(path.read_bytes()).hexdigest())
    Path('runs/'+tag+'.json').write_text(json.dumps(hist,indent=2)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
