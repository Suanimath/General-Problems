"""Matched post-generation trials. 2,040 initial designs, identical batches
and stage lengths for each family and glass order. Count root work separately.
"""
from r3_tune import *
from r3_compact import final_check
from base import grid
from pathlib import Path
from hashlib import sha256
import json
TAG='r3match6'
ARMS=['split','moments','calibrated']
K=2040
STAGES=[(2040,[(12,.066,25),(8,.26,17)]),(192,[(1,.94,26),(9,2.1,19)]),
        (40,[(2,5.,30),(3,9.,19)])]


def prepare():
    groups=[];groups_ids=[];meta=[]
    seed=np.load('models/r3g6full_seeds.npz')
    tab=seed['rows']
    side=V[seed['i'][:,0]]>V[seed['i'][:,1]]
    for rev in range(2):
        p=np.load('models/r3s%d_seeds.npz'%rev)
        f=json.loads(Path('runs/r3s%d.json'%rev).read_text())
        assert f['repetitions']==12 and f['cap']==384 and len(p['z'])==384*12
        j0=(np.arange(12)[:,None]*384+np.arange(170)).ravel()
        for a,label in enumerate(ARMS):
            if a==0:
                data=p;j=j0
                modes=list(range(12))
            else:
                data=seed
                # Styles 4,5,6 and 13 produce no acceptable candidate. Split
                # the quota uniformly across the eight remaining open styles.
                modes=([0,1,2,3,4,5,6,7,10,11,12,13]if a==1 else [8,9,14,15,16,17])
                rows=[np.flatnonzero((side==rev)&(tab[:,25]==mode))for mode in modes]
                active=[v for v in rows if len(v)]
                assert all(len(v)>=K//len(active)for v in active)
                j=np.concatenate([v[:K//len(active)]for v in active])
            z,i,s=[data[t][j]for t in ('z','i','s')]
            assert len(j)==K and np.all((V[i[:,0]]>V[i[:,1]])==rev)
            groups.append((z,i,s))
            groups_ids.append(j)
            meta.append(dict(label=label,reverse=rev,candidates=K,forms=modes,
                        proposal_equations=len(modes)*1125750,glass_pairs=len(np.unique(i,axis=0)),
                        curved=int(sum(s==0)),seed_sha256=sha256(z.tobytes()+i.tobytes()+s.tobytes()).hexdigest()))
    return list(map(np.stack,zip(*groups))),np.stack(groups_ids),meta


def run():
    t=time.monotonic()
    (z,i,s),ids,meta=prepare()
    initial_z=z.copy();initial_i=i.copy();initial_s=s.copy()
    sl=np.broadcast_to(np.arange(K),ids.shape).copy()
    arms=len(meta)
    saved=dict(initial_z=initial_z,initial_i=initial_i,initial_s=initial_s,seed_ids=ids)
    for t0,(n,steps)in enumerate(STAGES):
        assert z.shape[1]==n
        results=[]
        block=[340,96,20][t0]
        for j in range(0,n,block):
            a=np.s_[:,j:j+block]
            # All arms in each call, same order and convergence budget.
            az,beh=optimize(z[a].reshape(-1,9).copy(),i[a].reshape(-1,2).copy(),
                s[a].ravel(),steps,eps=3.e-6,ret=True)
            results.append((az.reshape(arms,-1,9),beh.reshape(arms,-1)))
        z,c=[np.concatenate(r,axis=1)for r in zip(*results)]
        assert np.all(np.isfinite(c))
        for name,v in zip(('z','i','s','c','rank'),(z,i,s,c,sl)):saved[name+str(t0)]=v
        print('stage',t0,'best proxy',c.min(axis=1),'dt',time.monotonic()-t)
        if t0+1<len(STAGES):
            pick=np.argsort(c,axis=1,kind='stable')[:,:STAGES[t0+1][0]]
            z,i,s,sl=[a[np.arange(arms)[:,None],pick]for a in (z,i,s,sl)]
    w,r,v=final_check(z.reshape(-1,9),i.reshape(-1,2),s.ravel().astype(np.int32))
    z=w.reshape(z.shape);r=r.reshape(s.shape);v=v.reshape(s.shape)
    for j,q in enumerate(meta):
        ok=np.flatnonzero(v[j]<=0.)
        k=ok[np.argmin(r[j,ok])]
        q.update(best=int(k),step0_rank=int(sl[j,k]),front_index=int(ids[j,sl[j,k]]),proxy_rms=float(r[j,k]),
            native_eligible=len(ok),glass=[names[l]for l in i[j,k]],
            final_slot=int(s[j,k]),stage0_quantiles=np.quantile(saved['c0'][j],[0.,.1,.25,.5,.9]).tolist(),
            below_1p5=int(np.sum(saved['c0'][j]<1.5)))
        print(q['label'],q['reverse'],q['glass'],q['proxy_rms'])
    count=sum(n*9*(len(grid(steps[-1][0])[0])+sum(11*len(grid(k)[0])*nt for k,mu,nt in steps))
              for n,steps in STAGES)+STAGES[-1][0]*9*len(grid(5)[0])
    np.savez_compressed('models/'+TAG+'.npz',z=z,i=i,s=s,rms=r,v=v,**saved)
    doc=dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),arms=meta,efl=100.999997,
             stages=STAGES,scheduled_labels_excluding_generation_per_arm=count,elapsed=time.monotonic()-t)
    Path('runs/'+TAG+'.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':run()
