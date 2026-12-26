"""Reconstruct all LDG-EA categorical draws, budgets and worker seeds independently.
This never calls the optimizer or its model routines. Numeric data suffice.
"""
from record_ldg import *
import math
FWD_RAYS=6396
MASKED_RAYS=8664
THRESHOLD=0.0005585385935856335

def job_cost(rows,include_metadata=False):
    n=sum(r['evaluations_used'] for r in rows)
    g=sum(r['post_optimization_gradient_evaluations_used'] for r in rows)
    npost=sum(int(r['param']['enable_post_optimization']) for r in rows)
    # Each search export is validated once; a post job also validates the
    # conversion and the two ends and may rescore the solver's returned point.
    fmin=int(include_metadata)+n+len(rows)+3*npost+2*g
    return dict(calls=n,jobs=len(rows),post=npost,jac=g,forward_min=fmin,forward_max=fmin+npost,
                forward_min_rays=fmin*FWD_RAYS,forward_max_rays=(fmin+npost)*FWD_RAYS,jac_rays=g*FWD_RAYS)

def draw(rng,pop,pmf,offset,draws):
    group=[]
    n=0
    while len(group)<pop and n<draws:
        n+=1
        d=tuple(int(rng.choice(len(p),p=p))+l for p,l in zip(pmf,offset,strict=True))
        if d not in group:group.append(d)
    backfill=pop-len(group)
    for _ in range(backfill):
        group.append(tuple(int(rng.integers(len(p)))+l for p,l in zip(pmf,offset,strict=True)))
    seeds=rng.integers(0,2**31-1,size=pop).tolist()
    return group,seeds,n-pop+backfill,backfill

def update(pmf,elite,offset,alpha,eps):
    out=[];K=0.
    for i,p in enumerate(pmf):
        freq=np.bincount(elite[:,i]-offset[i],minlength=len(p))/len(elite)
        q=alpha*freq+(1.-alpha)*p
        q=eps+(1.-len(p)*eps)*(q/q.sum())
        q/=q.sum()
        K+=float(np.sum(q*np.log(q/p)))
        out.append(q)
    return out,K

def verify(report,hist,template_tol=0.):
    s=report['summary'];m=report['meta'];allrows=report['records']
    require(report['upstream']==UPSTREAM and abs(m['baseline_loss']-THRESHOLD)<=template_tol,'pin and baseline')
    require(s['ablation_distribution']=='False' and s['inverse_curvatures']=='False','distribution and encoding')
    offset=m['descriptor_lower_bounds'];ncat=m['descriptor_support_sizes']
    require(offset==[1]+[0]*15 and ncat==[1]+9*[2]+6*[120],'support')
    p=[np.ones(n)/n for n in ncat];eps=1./(len(p)*(max(ncat)-1))
    seed=int(s['seed']);rng=np.random.default_rng(seed)
    cap=int(s['descriptor_optimizer_max_evals_per_descriptor']);nmax=int(s['max_evals'])
    spent=0;ar={};gens=[];k=0
    for gen,h in enumerate(hist):
        require(int(h['generation'])==gen and int(h['seed'])==seed,'order')
        count=min(int(s['lambda']),math.ceil((nmax-spent)/cap))
        group,ids,retries,fill=draw(rng,count,p,offset,int(s['max_regenerations']))
        rows=allrows[k:k+count]
        require(count==len(rows) and group==[ident(q)for q in rows] and ids==[q['random_seed']for q in rows],
                f'draws {gen}')
        for j,r in enumerate(rows):
            a=r['param']
            require(r['index']==j+k+1 and r['generation']==gen,'index')
            require(a['run_seed']==seed and a['random_seed']==ids[j] and tuple(a['descriptor'])==group[j],'job identity')
            encoded=(json.dumps(dict(mode='descriptor_search',payload=a),indent=2,sort_keys=True)+'\n').encode()
            require(hashlib.sha256(encoded).hexdigest()==r['input_sha256'],'input checksum')
            require(a['maxfevals']==min(cap,nmax-spent-j*cap) and 0<r['evaluations_used']<=a['maxfevals'],'budget')
            require(0<=r['post_optimization_gradient_evaluations_used']<=a['post_optimization_max_gradient_evals'],'gradient budget')
            key=ident(r)
            if key not in ar or r['after']['F']<ar[key]['after']['F']:ar[key]=r
        k+=count
        spent+=sum(v['evaluations_used']for v in rows)
        top=np.argsort([x['after']['F']for x in rows])[:int(s['mu'])]
        p,kl=update(p,np.asarray(group)[top],offset,float(s['alpha']),eps)
        values=np.array([x['after']['F']for x in ar.values()])
        require(int(h['archive_size'])==len(ar) and int(h['descriptor_evaluations_used'])==k and
              int(h['evaluations_used'])==spent,'cumulative counts')
        require(np.allclose([float(h[key])for key in ('best_objective','mean_objective','median_objective','probability_model_kl_divergence')],
             [values.min(),values.mean(),np.median(values),kl],rtol=3.e-14,atol=3.e-14),'reductions')
        gens.append(dict(gen=gen,budget=job_cost(rows),spent=spent,retries=retries,backfill=fill,
             elite=[rows[j]['index']for j in top],kl=kl,best=values.min(),archive=len(ar),
             under_template=int(np.sum(values<THRESHOLD))))
    require(sorted(report['winners'])==sorted(r['index']for r in ar.values()),'survivors')
    require(spent==nmax and k==len(allrows),'final')
    return dict(seed=seed,cost=job_cost(allrows,True),before=min(r['before']['F']for r in allrows),
             after=gens[-1]['best'],generations=gens)

def check(root):
    x=read(root/'records.json')
    result=verify(x,tables(root/'history.csv'))
    replay=list((root/'author').glob('*.json'))
    if replay:
        cs=read(root/'candidates.json');ds=[]
        for name,y in cs.items():
            v=read(root/'author'/(name+'.json'))
            require(all(y[a]==v[a]for a in ['f','q','ids','free']),'replay identity')
            ds.append(abs(y['F']-v['F']))
        result['replay']=dict(n=len(ds),max_abs=max(ds))
    if 'paraxial_sensor' in x['records'][0]:
        ratios=[];changed=[]
        for r in x['records']:
            delta=r['conversion_delta']
            predicted=min(0.,r['paraxial_sensor']-.1)**2 if r['param']['enable_post_optimization'] else 0.
            if abs(delta)>1.e-8:changed.append([r['index'],r['paraxial_sensor'],delta,predicted])
            ratios.append(abs(delta-predicted)/max(1.,r['before']['F']))
        result['conversion']=dict(max_scaled_error=max(ratios),changes=changed)
    save(root/'checked.json',result)
    print(root.name,len(result['generations']),result['cost']['calls'],result['after'],result.get('replay','-'))

if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('name',nargs='+')
    for k in ap.parse_args().name:check(DATA/k)

