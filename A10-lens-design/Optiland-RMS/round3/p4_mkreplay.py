"""Matched physical-glass budgets for the tree and its ablations.

Candidate generation is accounted separately. In the matched stage, the
same number of distinct catalogues in each arm are traced on GPU at every
level. Failure is charged in full; neither the initial hypothesis nor a
barycentric material is promoted to a submitted prescription.
"""
from p4_correl import *
import os
def prepare(panel,dst,require='188',profile='fixed',model='local'):
    t=time.monotonic()
    cfgs=panel.split(',')
    groups=[];ac=[]
    for k,key in enumerate(cfgs):
        p=dict(np.load('models/'+key+'.npz'))
        options=list(zip(p['seed'],p['ids']))
        for h,id in zip(p['stage'],p['atoms']):options.append((h,id))
        candidates={};seeds=[]
        for j,z in enumerate(p['x']):
            entry=response(key+':'+str(j),policy=model)
            seeds.append(entry)
        for j,id in options:
            data=seeds[int(j)]
            d=np.r_[V[id].ravel()-data['v'][25:],1.]
            u=data['N']@d
            radius=np.linalg.norm(u*qc.metric[qc.geoid])
            radius0=np.linalg.norm(d[:-1]*qc.metric[25:])
            a=min(1.,1.6/max(1.e-12,radius))
            z=data['x'].copy()
            z[qc.geoid]+=a*u
            z[25:]=qc.h[id].ravel()
            val=float(d@data['Q']@d)
            risk=.00006*radius**2+.00015*radius0**2
            rank=val+risk
            if tuple(id) not in candidates or rank<candidates[tuple(id)][0]:
                candidates[tuple(id)]=(rank,z,data['x'],radius,radius0,j)
        order=sorted(candidates,key=lambda code:candidates[code][0])
        groups.append([(code,*candidates[code]) for code in order])
        ac.append(len(order))
        print(key,len(order),groups[-1][0][1],desc(np.array(order[0])),flush=True)

    n=min(int(require),min(ac))
    if profile=='fixed':
        selected=[(g,*v) for g,li in enumerate(groups)for v in li[:n]]
    else:
        selected=[];seen=set()
        for g,i in sorted([(a,b)for a,L in enumerate(groups)for b in range(len(L))],key=lambda t:groups[t[0]][t[1]][1]):
            it=groups[g][i]
            if it[0] in seen:continue
            selected.append((g,*it));seen.add(it[0])
            if len(selected)==int(require):break
    c,I,R,X,U,a,b,h=map(np.asarray,zip(*selected))
    np.savez('models/'+dst+'.npz',arm=c,I=I,cost=R,x=X,prior=U,geometry=a,index=b,stage=h,names=cfgs)
    print('ready',dst,'cases',len(X),'unique',len(np.unique(I,axis=0)),'arms',len(groups),
      'median',np.median(a),np.median(b),time.monotonic()-t)

def replay(src,dst,action='joint',first='45',last='18',budget='standard'):
    from p4_fast import optimize,cp,hashlib,source
    d=dict(np.load('models/'+src+'.npz'))
    idx=np.arange(len(d['arm']))
    X=d['x'].copy();I=d['I'];group=d['arm'];names=d['names']
    assert np.max(abs(X[:,25:]-qc.h[I].reshape(len(I),-1)))<1.e-10
    if action=='geometry':X[:,:25]=d['prior'][:,:25]
    elif action=='damped':X[:,:25]=.56*X[:,:25]+.44*d['prior'][:,:25]
    else:assert action=='joint'
    if budget=='standard':
        plan=[(5,1.1,34,.00035,15),(7,5.,32,.00011,17),(7,24.,37,.00004,23),(13,80.,24,.000011,35)]
    else:plan=[(5,1.,24,.0004,13),(7,8.,26,.00009,17),(7,26.,19,.000035,22),(13,80.,14,.000011,32)]

    history=[];trace=[];t0=time.monotonic()
    arms=np.unique(group)
    allocations=[int(first)*2,int(first),int(last),min(10,int(last))]
    for stage,(level,penalty,it,damp,dual) in enumerate(plan):
        arrays=[]
        for t in range(0,len(idx),{5:497,7:331,13:209}[level]):
            m={5:497,7:331,13:209}[level];s=slice(t,t+m)
            z,v=optimize(X[s],level,it,penalty,damp,cycles=dual,aim=4)
            X[s]=z;arrays.append(v)
        v=np.vstack(arrays);seq=np.argsort(v[:,0])
        ledger=dict(level=level,penalty=penalty,iterations=it,dual=dual,rows=[])
        success=[]
        for k in arms:
            cases=seq[group[idx[seq]]==k]
            ok=cases[v[cases,-1]==0]
            success.append(ok)
            j=ok[0] if len(ok)else cases[0]
            q=I[idx[j]]
            row=dict(arm=names[k],total=len(cases),accepted=len(ok),best=float(v[j,0]),slack=float(v[j,2]),
                rms0165=int((v[cases,0]<.165).sum()),rms0170=int((v[cases,0]<.170).sum()),
                median=float(np.median(v[cases,0])),indices=q.tolist(),glasses=desc(q))
            ledger['rows'].append(row)
            print(dst,level,names[k],len(cases),len(ok),row['best'],row['rms0165'],row['rms0170'],row['glasses'],flush=True)
        limit=min([allocations[stage]]+[len(a)for a in success])
        if limit<1:raise ArithmeticError('empty arm')
        keep=np.concatenate([a[:limit]for a in success])
        keep=keep[np.argsort(v[keep,0])]
        ledger.update(quota=int(limit),elapsed=time.monotonic()-t0)
        history.append(ledger);trace.append(np.column_stack([idx,v]))
        idx=idx[keep];X=np.ascontiguousarray(X[keep])

        np.savez('models/'+dst+'.npz',x=X,I=I[idx],cost=v[keep],arm=group[idx],idx=idx,src=src)
        np.savez_compressed('runs/'+dst+'_phases.npz',*trace)
        save('runs/'+dst+'_replay.json',dict(src=src,mode=action,plan=budget,history=history,
             kernel=hashlib.sha256(source().encode()).hexdigest(),precision='float64',duty=os.getenv('RMS_DUTY'),
             device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])

