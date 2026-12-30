"""Equal optical calls across slots. Interior-air-plane fitting has one
extra coordinate, costing an additional trace per iteration. Budget per
grid is 90*k+1, allowing 10*k or 9*k iterations as appropriate.
"""
from d5gc_orders import *
import time
DEFAULT=[(3,4,4,1.4,.023,1.e-5),(5,6,3,8.,.009,1.e-5),(7,9,2,88.,.003,1.e-6)]
SHORT=[(3,4,3,1.4,.023,1.e-5),(5,6,2,8.,.009,1.e-5),(7,9,1,88.,.003,1.e-6)]
def checks(x,i,s,idx):
    out=[]
    for j in idx:
        try:
            u,g,a=trace(x[j],i[j],s[j],16,64,full=True)
            d,k,c=trace(x[j],i[j],s[j],32,128,full=True)
            y,v,h=trace(x[j],i[j],s[j],16,64,fixed=True,full=True)
        except ArithmeticError:continue
        out.append(dict(row=int(j),score=u@u,slack=min(g),active=int(np.argmin(g)),dense=d@d,
            slack_dense=min(k),fixed=y@y,slack_fixed=min(v),fc=a[10],A=a[16],F=a[9],frac=x[j,7],slot=int(s[j])))
    return out
def run(src='d5gc_orderA',tag='d5gc_orderFit',quota='6',budget='default',arms='-',variant='4',cols='-'):
    q=int(quota);mode=int(variant)
    assert host and src.startswith('d5gc_')and tag.startswith('d5gc_') and src!=tag
    plan=DEFAULT if budget=='default'else SHORT
    model=Path('models/'+src+'.npz');a=np.load(model)
    data=json.loads(Path('runs/'+src+'.json').read_bytes())
    assert hashlib.sha256(model.read_bytes()).hexdigest()==data['digest']
    groups=[k for k,r in enumerate(data['runs']) if r['kept']>=q and (arms=='-'or r['mode']in arms.split(','))
            and (cols=='-'or r['slot'] in map(int,cols.split(',')))]
    assert groups
    cfg=dict(src=src,source=data['digest'],tag=tag,quota=q,groups=groups,variant=mode,plan=plan,
          digest=hashlib.sha256(cpusource().encode()+G.tobytes()+Path(__file__).read_bytes()).hexdigest())
    dst=Path('runs/'+tag+'.json')
    assert not dst.exists()
    folder=Path('runs/'+tag+'_parts');folder.mkdir(exist_ok=True)
    head=folder/'config.json'
    if not head.exists():head.write_text(json.dumps(cfg,indent=1))
    else:assert json.loads(head.read_bytes())==json.loads(json.dumps(cfg))
    rows=[];manifest=[]
    for g in groups:
        user=data['runs'][g];take=np.flatnonzero(a['group']==g)[:q]
        idx=np.array(take);x=a['z'][idx].copy(order='C');i=a['I'][idx];s=a['s'][idx]
        slot=int(s[0]);assert np.all(s==slot)
        f=folder/('arm%03d.npz'%g)
        if f.exists():
            with np.load(f)as v:
                assert np.array_equal(idx,v['origin'])
                x,r,b,stats,elapsed=[v[k]for k in ('z','cost','meta','statistics','elapsed')]
        else:
            tic=time.process_time()
            stats=[]
            for n,m,k,mu,damp,eps in plan:
                limit=k*(9 if slot==4 else 10)
                r,b,c=fitcpu(x,i,s,n,m,limit,mu,damp,eps,mode)
                assert np.all(b[:,30]==90*k+1)and np.all(np.isfinite(r))
                stats.append(np.column_stack([r,b[:,26:31],c]))
            stats=np.array(stats)
            elapsed=time.process_time()-tic
            tmp=f.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,origin=idx,z=x,cost=r,meta=b,statistics=stats,elapsed=elapsed);tmp.replace(f)
        rows.append((x,i,s,np.full(q,g),idx,r,b,stats.transpose(1,0,2)))
        manifest.append([str(f),hashlib.sha256(f.read_bytes()).hexdigest(),float(elapsed)])
        print(tag,g,user['order'],user['mode'],slot,float(min(r)),int(sum(r<.005)),round(float(elapsed),2),flush=True)
    X,I,S,L,K,R,B,T=map(np.concatenate,zip(*rows))
    order=np.argsort(R,kind='stable')
    X,I,S,L,K,R,B,T=[v[order]for v in (X,I,S,L,K,R,B,T)]
    path=Path('models/'+tag+'.npz');tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,z=X,I=I,s=S,group=L,source=K,cost=R,meta=B,statistics=T);tmp.replace(path)
    amount=sum(90*k+1 for n,m,k,mu,damp,eps in plan)
    rays=sum((90*k+1)*len(nodes(n,m))*9 for n,m,k,mu,damp,eps in plan)
    assert np.all(T[:,:,5].sum(1)==amount)
    report=[]
    for g in groups:
        v=np.flatnonzero(L==g)
        d=data['runs'][g]
        b=checks(X,I,S,v)
        valid=[r for r in b if min(r['slack'],r['slack_dense'],r['slack_fixed'])>=0.]
        best=min(valid,key=lambda v:v['dense'])if valid else None
        report.append(dict(group=g,slot=d['slot'],mode=d['mode'],order=d['order'],evaluations=q*amount,
            proposal_calls=d['counts'][-4],min_cost=float(min(R[v])),median=float(np.median(R[v])),
            valid=len(valid),lowest=best,checks=b))
    cfg.update(device='single-core CPU',precision='FP64',digest_model=hashlib.sha256(path.read_bytes()).hexdigest(),
       per_start=amount,per_arm=amount*q,scheduled_ray_checks=q*rays,manifest=manifest,
       total_cpu=sum(r[-1]for r in manifest),ranked=report)
    dst.write_text(json.dumps(cfg,indent=1)+'\n')
    for v in (0,1):
        ok=[r['lowest']for r in report if r['lowest']is not None and r['order']==v]
        print('best direct',v,min(ok,key=lambda r:r['dense'])if ok else None,flush=True)
if __name__=='__main__':run(*sys.argv[1:])
