"""Test the precommitted d5_newprior arms. Distinct search starts and actual
work, including nominal failed rays, are retained even for repeated choices.
Each grid has exactly the same solve budget for every list in this batch."""
from d5_chordcam import *
from collections import defaultdict
import d5gc_meter as meter
def prepare(data,k,namesets,sites,starts):
    anchor,old,_=load("d5_bestApex")
    out=[]
    for method in namesets:
        for h,q in enumerate(data['tests'][method]['top'][:k]):
            pair=np.asarray([names.index(v)for v in q['glasses']])
            z=anchor.copy()
            z[:3]*=np.repeat((G[old,1]-1.)/(G[pair,1]-1.),2)[:3]
            z[[3,5]]*=G[pair,1]/G[old,1]
            for kind in starts:
                for slot in sites:
                    x=(z if kind=='reduced' else anchor).copy()
                    x[8]=1.-1.e-5
                    out.append((method,h,slot,kind,pair,x))
    spec,I,Y=zip(*[(r[:-2],r[-2],r[-1])for r in out])
    return list(spec),np.array(I),np.array([q[2]for q in spec],np.int32),np.array(Y)
def run(label='d5_nfitA',num='6',slots='10',initial='reduced,raw',steps='36,27,18',arms='abbe,bd,thin,total,totalIn,shrink',policy='4'):
    assert label.startswith("d5_nfit")
    path=Path('runs')/(label+'.json')
    assert not path.exists()
    t=time.monotonic();cpu=time.process_time()
    src=Path('runs/d5_newprior.json');data=json.loads(src.read_bytes())
    lists=arms.split(',')
    spec,I,S,Y=prepare(data,int(num),lists,list(map(int,slots.split(','))),initial.split(','))
    X=Y.copy()
    assert len(spec)==len(lists)*int(num)*len(slots.split(','))*len(initial.split(','))
    if host:
        solver=fitcpu;signature=cpusource();desc='CPU'
        cpu_kernel()
    else:
        assert os.environ['NVIDIA_TF32_OVERRIDE']=='0'
        from d5_chordgpu import fitgpu,dev,source5
        solver=fitgpu;signature=source5();desc=dev()
    digest=lambda b:hashlib.sha256(b).hexdigest()
    cfg=dict(source=digest(src.read_bytes()),precision='FP64',device=desc,catalogue=digest(G.tobytes()),
             solver=digest(signature.encode()),driver=digest(Path(__file__).read_bytes()),arms=arms,
             init=digest(Y.tobytes()+I.tobytes()+S.tobytes()),spec=spec,policy=policy,
             generation_ms=data['wall_ms'],preflight_s=time.monotonic()-t)
    grids=[(3,4,1.4,.023,1.e-5),(5,6,8.,.009,1.e-5),(7,9,88.,.003,1.e-6),(10,16,220.,.0005,1.e-7)]
    rows=[];total=0;ray=0;amount=0;rec=[]
    for step,(n,m,mu,damp,eps)in zip(map(int,steps.split(',')),grids):
        tic=time.monotonic();clk=time.process_time()
        R,B,C=solver(X,I,S,n,m,step,mu,damp,eps,int(policy))
        k=step*9+1;total+=k;ray+=k*9*len(nodes(n,m));amount+=step
        assert np.all(B[:,30]==k) and np.isfinite(R).all()
        rows.append(np.column_stack((R,B[:,26:31],C)))
        rec.append(dict(grid=[n,m],steps=step,mu=mu,damp=damp,eps=eps,calls=k,
                    cpu_s=time.process_time()-clk,wall_s=time.monotonic()-tic))
        print(label,'fit',n,m,R.min(),int((R<.005).sum()),len(X),rec[-1]['cpu_s'],flush=True)


    # No per-arm truncation or re-ranking after inspecting earlier arms.
    samples=[];groups=defaultdict(list);meter.read(True)
    for ix,((method,h,slot,kind),x,i)in enumerate(zip(spec,X,I)):
        meter.read(True)
        item=dict(ix=ix,slot=slot,start=kind,method=method,order=h,ids=[names[j]for j in i])
        for n,m,attr in [(16,64,'common'),(32,128,'dense')]:
            rc,a=meter.call(x,i,slot,n,m,full=True,fixed=True)
            item[attr]=dict(rc=int(rc))
            if rc==1:item[attr].update(score=a[26],slack=a[27],F=a[9],fc=a[10])
        item['actual']=meter.read()
        item['passed']=min(item[k].get('slack',-1.) for k in ('common','dense'))>=-1.e-9
        samples.append(item);groups[method].append(item)
    summ=[]
    for method,group in groups.items():
        ok=[v for v in group if v['passed']]
        best=min(ok,key=lambda v:v['common']['score'],default=None)
        note=dict(method=method,count=len(group),passed=len(ok),best=best,nominal_trace_calls=total*len(group),
             nominal_rays=ray*len(group),jacobians=amount*len(group),
             check_rays_started=sum(v['actual']['rays_started']for v in group),
             check_rays_finished=sum(v['actual']['rays_finished']for v in group))
        print(method,len(ok),len(group),best and [best['ids'],best['common']['score'],best['dense']['score']],flush=True)
        summ.append(note)
    model=Path('models')/(label+'.npz')
    np.savez_compressed(model,I=I,z=X,s=S,start=Y,meta=B,cost=R,track=np.stack(rows))
    cfg.update(stages=rec,samples=samples,summary=summ,model=digest(model.read_bytes()),
               cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-t)
    path.write_text(json.dumps(cfg,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':run(*sys.argv[1:])

