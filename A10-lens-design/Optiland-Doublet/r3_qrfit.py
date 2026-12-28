"""Identical continuation schedule after each quadratic construction.
The analytic construction costs depend on the number of real roots.
No CPU polish. Locked CPU evaluation is separate.
"""
from r3_rearfit import *


def run(tag='r3qrA',quota=128):
    import cupy as cp
    from gpu import optimize,grids
    tags=[tag+str(k)+str(j)for k in [0,1]for j in [0,1]]
    start=time.monotonic();arrays=[];doc=[]
    for name in tags:
        a=np.load('models/'+name+'_seeds.npz')
        branches=np.unique(a['id']%2)
        per=2*quota//len(branches)
        first=np.r_[*(np.flatnonzero(a['id']%2==j)[:per] for j in branches)]
        assert len(first)==quota*2
        arrays.append((a['z'][first],a['i'][first],a['s'][first],a['id'][first]))
        doc.append(dict(tag=name,starts=len(first),identities=len(np.unique(a['id'][first]//2)),
                        construction=read('runs/'+name+'.json'),trace=[]))
    z,i,s,index=[np.ascontiguousarray(np.concatenate(q))for q in zip(*arrays)]
    track=np.repeat(np.arange(4),2*quota);side=index%2
    snapshots={}
    print('device',cp.cuda.runtime.getDeviceProperties(0)['name'],'z',z.shape)
    schedules=[([(12,.20,14),(8,1.,10)],32),([(2,7.,15),(3,60.,8)],6),([(4,400.,10),(5,4000.,5)],1)]
    for step,(stages,n)in enumerate(schedules):
        pieces=[]
        for j in range(0,len(z),768):
            args=slice(j,j+768)
            X,v=optimize(z[args],i[args],s[args],stages,eps=3.e-6,ret=True)
            X[:,8]=np.clip(X[:,8],-.999997,.999997)
            pieces.append(X)
        z=np.concatenate(pieces)
        scores=[];violations=[]
        for j in range(0,len(z),384):
            sl=slice(j,j+384)
            pace(cp)
            q=grids(cp.asarray(z[sl]),cp.asarray(G[i[sl]]),cp.asarray(s[sl]),[8,3,5][step],0.)[:,0]
            scores.append((cp.linalg.norm(q[:,:-NC],axis=1)*1.e3).get())
            violations.append(cp.max(q[:,-NC:],axis=1).get())
        cost,vio=np.concatenate(scores),np.concatenate(violations)
        rank=cost+np.maximum(vio,0.)*[1.e3,4.e4,2.e6][step]
        for k,value in dict(z=z,i=i,s=s,track=track,index=index,rms=cost,violation=vio).items():
            snapshots[k+'_'+str(step)]=value.copy()
        next0=[]
        for j in range(len(tags)):
            idx=np.flatnonzero(track==j)
            kk=idx[np.argsort(rank[idx],kind='stable')]
            branches=np.unique(side[kk])
            per=2*n//len(branches)
            for h in branches:
                chosen=kk[side[kk]==h][:per]
                assert len(chosen)==per
                next0.extend(chosen)
            best=kk[0]
            doc[j]['trace'].append(dict(scheduled=len(idx),kept_each=per,best_rms=float(cost[best]),
                top_id=int(index[best]),worst_violation_best=float(vio[best]),eligible_proxy=int(np.sum(vio[idx]<=0.))))
        print('step',step,'times',round(time.monotonic()-start,2),'best RMS',[round(d['trace'][-1]['best_rms'],8)for d in doc])
        z,i,s,track,index,side=[q[next0] for q in (z,i,s,track,index,side)]
    np.savez_compressed('runs/'+tag+'_fit.npz',**snapshots)
    Path('runs/'+tag+'_fit.json').write_text(json.dumps(dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
              arms=doc,schedules=schedules,seconds=time.monotonic()-start),indent=2)+'\n')


def validation(tag='r3qrA'):
    from r3_outcome import certify
    results=[]
    doc=read('runs/'+tag+'_fit.json');a=np.load('runs/'+tag+'_fit.npz')
    track,i,z,id,vio,cost=[a[k+'_2'] for k in ('track','i','z','index','violation','rms')]
    P=catalog();ref=load(doc['arms'][0]['construction']['reference'])[1]
    if V[ref[0]]>V[ref[1]]:P=P[len(P)//2:]
    assert np.array_equal(P[id//2],i)
    for j,r in enumerate(doc['arms']):
        for side in [0,1]:
            use=(track==j)&(id%2==side)
            if not use.any():
                assert np.sum(track==j)==12
                # With only one physical branch, validate the two leaders.
                use=(track==j)
                missing=True
            else:missing=False
            a0=np.flatnonzero(use)
            valid=a0[vio[a0]<=0.]
            if len(valid):a0=valid
            order=np.argsort(cost[a0]+np.maximum(vio[a0],0.)*2.e6,kind='stable')
            h=a0[order[1 if missing and len(order)>1 else 0]]
            result=certify(r['tag']+'root'+str(side),z[h],i[h],10)
            results.append(dict(arm=r['tag'],branch=int(id[h]%2),pair_index=int(id[h]//2),selected=int(h),
                 proxy_um=float(cost[h]),**result))
    Path('runs/'+tag+'_fit_locked.json').write_text(json.dumps(results,indent=2)+'\n')
    for v in results:print(v['arm'],v['branch'],v['glass'],v['score'],v['eligible'])


if __name__=='__main__':
    if sys.argv[1:2]==['eval']:validation(*sys.argv[2:])
    else:run(*sys.argv[1:2],*map(int,sys.argv[2:]))

