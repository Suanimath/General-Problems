"""Multi-coordinate descent on the quartic response. Every pair sweep operates
on the actual table of catalogue spectra, with all six variables moving in turn.
"""
from q4_tensor import *
from collections import Counter
def known():
    seen=set()
    for file in Path('models').glob('*_ranks.npz'):
        z=np.load(file)
        if 'I'in z:seen.update(map(tuple,z['I']))
    for s in ['q4pairOpt','q4stage1p','q4swTry4','q4ball2Try']:
        f=Path('models/'+s+'.npz')
        if f.exists():seen.update(map(tuple,np.load(f)['I']))
    return seen
def best_rows(P,m,rng):
    def top(M):
        ix=M.argmin(axis=1)
        rows=np.arange(len(ix));values=M[rows,ix]
        a=np.argpartition(values,min(m,len(ix)-1))[:m]
        scale=0.0025
        # Two soft selections supplement the deterministic argmin rows.
        s=values-rng.gumbel(size=len(values))*scale
        b=np.argpartition(s,min(4,len(ix)-1))[:4]
        i=np.r_[a,b]
        return i,ix[i]
    a,b=top(P)
    d,c=top(P.T)
    return np.r_[a,c],np.r_[b,d]
def diverse(scores,beam,rng,prior=(),noise=.0):
    order=sorted(scores,key=lambda s:scores[s]-noise*rng.gumbel())
    fronts=Counter();rear=Counter();shape=Counter();chosen=[]
    for b in [1,2,4,16,64]:
        for code in order:
            if code in prior or code in chosen:continue
            if fronts[code[:2]]>=b or rear[code[2:]]>=b or shape[code[2:4]]>=2*b:continue
            chosen.append(code);fronts[code[:2]]+=1;rear[code[2:]]+=1;shape[code[2:4]]+=1
            if len(chosen)>=beam:return chosen
    return chosen
def run(label,model='q4curv',r='1.03',beam='15',steps='5',alpha='.0002',beta='.00028',correction='0',seed='98112',limit='512'):
    u=dict(np.load('models/'+model+'.npz'))
    anchor=str(u['anchor']);a=dict(np.load('models/'+anchor+'.npz'))
    mode=int(read('models/'+anchor+'.json')['slot'])
    T=optical(u,float(alpha),float(beta),float(correction))
    h0,cand,D,V=setup_domain(u,a,float(r))
    rng=np.random.default_rng(int(seed))
    beam,steps,limit=map(int,(beam,steps,limit))
    seen=known()
    seeds=[tuple(v[0]for v in cand)]
    for tag in ('q4loc11','q4pmk11','q4psk11','q4loc10','q4loc12'):
        seeds.append(tuple(np.load('models/'+tag+'.npz')['i']))
    for tag in ('q4pv3','q4pv2','q4stage1'):
        data=np.load('models/'+tag+'.npz')
        seeds.extend(map(tuple,data['I'][:3]))
    for tag in ('rear_1','rear_2','rear_3','altbasin_1','altpairs_0','treeB_0','qc_1','qc_2','qc_3','bridge_1'):
        try:seeds.append(tuple(load(tag)[1]))
        except Exception:continue
    queue=list(dict.fromkeys(s for s in seeds if all(t in cand[k]for k,t in enumerate(s))))[:beam]
    visits={};used=set()
    tic=time.perf_counter()
    nlook=0
    for step in range(steps):
        pool={}
        for code in queue:
            used.add(code)
            delta=h[list(code)]-h0
            for j,k in itertools.combinations(range(6),2):
                S=poly(T,delta.ravel(),j,k)
                P=table(V[j],S,V[k])
                nlook+=P.size
                P[cand[j]==code[j]]=np.inf
                P[:,cand[k]==code[k]]=np.inf
                ix,iy=best_rows(P,15,rng)
                tmp=list(code)
                for m,n in zip(ix,iy):
                    tmp[j]=cand[j][m];tmp[k]=cand[k][n];key=tuple(tmp)
                    if key in used:continue
                    w=float(P[m,n])
                    if np.isfinite(w):pool[key]=w
        if not pool:break
        visits.update(pool)
        candidates={v:z for v,z in visits.items()if v not in used}
        if not candidates:break
        K=min(candidates,key=candidates.get)
        print(step,len(queue),len(candidates),min(candidates.values()),desc(K),round(time.perf_counter()-tic,2),flush=True)
        queue=diverse(candidates,max(beam*2//3,1),rng)
        queue+=diverse(candidates,beam-len(queue),rng,prior=queue,noise=.001)
        if not queue:break
    print('counts',nlook,len(visits),len(used),flush=True)
    if mode==11:novel={k:v for k,v in visits.items()if k not in seen}
    else:novel=visits
    chosen=sorted(novel,key=novel.get)[:limit//2]
    chosen+=diverse(novel,limit-len(chosen),rng,prior=set(chosen))
    if not chosen:return
    I=np.array(chosen)
    U=(h[I]-h0).reshape(-1,18)
    vals=terms(u,U)
    exact=evalpoly(T,U)
    stored=np.array([visits[t]for t in chosen])
    error=np.max(abs(stored-exact))
    assert error<1.e-7
    M=U@u['M'][:23].T
    W=u['W'][:23].reshape(23,-1)
    B=(U[:,:,None]*U[:,None,:]).reshape(len(U),-1)
    Z=.5*B@W.T
    shape=M+Z
    x=np.tile(a['x'],(len(I),1));x[:,25:]=h[I].reshape(-1,18)
    ref=x.copy()
    x[:,geoid]+=shape/metric[geoid]
    sur=vals[:,[0,1,2,4,5]].sum(1)
    best=sur.argmin()
    print('new',len(novel),'chosen',len(I),'pred',sur[best],'profile',np.linalg.norm(shape[best]),'error',error,desc(I[best]))
    save('runs/'+label+'.json',dict(anchor=anchor,model=model,r=float(r),beam=beam,steps=steps,alpha=float(alpha),beta=float(beta),
        correction=float(correction),seed=int(seed),visited=nlook,unique=len(visits),expansions=len(used),new=len(novel),chosen=len(I),
        elapsed=time.perf_counter()-tic,minimum=float(sur[best]),error=float(error),mode=mode))
    np.savez_compressed('models/'+label+'.npz',I=I,U=U,ref=ref,x=x,terms=vals,c=sur,val=stored,M=M,Z=Z)
if __name__=='__main__':run(*sys.argv[1:])
