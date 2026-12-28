"""Compare different discrete proposals at identical refinement budgets.
A fixed focal length and a tangent stop are shared by every arm.
"""
from r3_rearfit import *
from hashlib import sha256


def train(tag='r3mb',arms=3,top=512):
    from gpu import cp
    start=time.monotonic()
    pair=catalog();schedule=[
        ([],top),([(12,.20,4)],top),([(12,.80,10),(8,3.,10)],64),
        ([(2,12.,15),(3,80.,8)],12),([(4,500.,10),(5,4000.,5)],1)]
    assert 64<=top<=2048
    stages=[];raw={};configs=[]
    for j in range(arms):
        name=tag+str(j)
        d=read('runs/'+name+'.json')
        doc=np.load('models/'+name+'_seeds.npz')
        assert d['count']>=top and d['tag']==name
        half=len(pair)//2;P=pair[d['ordering']*half:(1+d['ordering'])*half]
        assert d['hash']==sha256(P.tobytes()).hexdigest()
        i=doc['i'][:top];s=doc['s'][:top];z=doc['z'][:top].copy()
        assert np.all(s==10) and np.array_equal(i,P[doc['id'][:top]])
        assert np.max(abs(z[:,8]-.999997))<1.e-12
        z[:,8]=.999997;z[:,7]=.5
        configs.append(dict(key=name,reference=d['reference'],order=d['ordering'],
              mode=d['mode'],construction=d['seconds']))
        stages.append((z,i,s))
    z,i,s=[np.ascontiguousarray(np.concatenate(x))for x in zip(*stages)]
    h=np.repeat(np.arange(arms),top)
    ids=np.tile(np.arange(top),arms)
    history=[];steps=0
    for k,(sch,keep) in enumerate(schedule):
        steps+=sum(r[2]for r in sch)
        t=time.monotonic();pieces=[]
        bs=576 if k<3 else 192
        for j in range(0,len(z),bs):
            sl=slice(j,j+bs)
            value=opt(z[sl],i[sl],s[sl],list(range(7)),sch,eps=3.e-6)
            pieces.append(value)
        z,r,v=[np.concatenate(x) for x in zip(*pieces)]
        assert np.all(z[:,8]==.999997)
        assert np.all(np.isfinite(r)) and np.all(np.isfinite(v))
        for name,x in dict(z=z,i=i,s=s,arm=h,id=ids,rms=r,viol=v).items():
            raw[name+str(k)]=x.copy()
        value=r+np.maximum(v,0.)*[1.e2,3.e2,2.e3,4.e4,2.e7][k]
        picks=[];scores=[]
        for j in range(arms):
            pos=np.flatnonzero(h==j)
            sel=pos[np.argsort(value[pos],kind='stable')[:keep]]
            assert len(sel)==keep
            picks.extend(sel)
            valid=pos[(v[pos]<=0.)&(r[pos]<100.)]
            b=valid[np.argmin(r[valid])]if len(valid) else None
            scores.append(dict(mode=configs[j]['mode'],scheduled=len(pos),kept=keep,valid=len(valid),
                best_index=None if b is None else int(b),best_pool_rank=None if b is None else int(ids[b])+1,
                best_pair=None if b is None else [names[k]for k in i[b]],
                dense_score=None if b is None else float((r[b]/20.)**2),
                below_line=int(np.sum(r[valid]**2<=400.*.00430065))))
        history.append(dict(steps=steps,elapsed=time.monotonic()-t,arms=scores))
        print('step',steps,round(time.monotonic()-start,2),[(d['valid'],d['dense_score'])for d in scores])
        z,i,s,h,ids=[p[picks]for p in (z,i,s,h,ids)]
    path=Path('runs/'+tag+'_paths.npz')
    np.savez_compressed(path,**raw)
    doc=dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),starts=top,arms=configs,
          history=history,schedule=schedule,seconds=time.monotonic()-start,
          sha256=sha256(path.read_bytes()).hexdigest())
    path.with_suffix('.json').write_text(json.dumps(doc,indent=2)+'\n')


def grade(tag='r3mb',select='124'):
    from r3_outcome import certify
    path=Path('runs/'+tag+'_paths.npz')
    d=read(path.with_suffix('.json'))
    assert sha256(path.read_bytes()).hexdigest()==d['sha256']
    a=np.load(path)
    records=[];cache={}
    for k in map(int,select):
        row=d['history'][k]
        for j,v in enumerate(row['arms']):
            item=dict(arm=j,steps=row['steps'],label=d['arms'][j],rank=v['best_pool_rank'])
            records.append(item);q=v['best_index']
            if q is None:
                item.update(eligible=False,violations=['no native feasible candidate']);continue
            z,i,s,h,r,vio=[a[key+str(k)]for key in ('z','i','s','arm','rms','viol')]
            ok=np.flatnonzero((h==j)&(r<100.)&(vio<=0.))
            assert ok[np.argmin(r[ok])]==q
            key=(tuple(z[q]),tuple(i[q]))
            if key not in cache:
                name=tag+'arm'+str(j)+'at'+str(row['steps'])
                result=certify(name,z[q],i[q],int(s[q]))
                if result['eligible']:
                    assert abs(result['score']-v['dense_score'])<1.e-9
                    assert abs(result['EFL']-100.999997)<1.e-9
                cache[key]=result
            item.update(cache[key])
        path.with_name(tag+'_validated.json').write_text(json.dumps(records,indent=2)+'\n')
    for r in records:print(r['steps'],r['arm'],r.get('glass'),r.get('score'),r['eligible'])


if __name__=='__main__':
    if sys.argv[1:2]==['eval']:grade(*sys.argv[2:])
    else:train(*sys.argv[1:2],*map(int,sys.argv[2:]))

