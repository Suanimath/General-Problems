"""DG22. Development matched starts and the previous in-house baseline.
The seed identifies a physical, unoptimized start, not a random search restart.
"""
from rank_dg import *
from ledger import feedback
def generate(seed,j,spec=CODE_F,mode='nominal'):
    rng=np.random.default_rng([seed,j])
    s=rng.choice([-1,1],size=2)
    z,g=templ(s,True)
    hot=mode=='stress'
    jigs=[0,1,2,4,5,7,8,9]
    z[jigs]*=np.exp(rng.uniform(-1.,1.,len(jigs))*(.075 if hot else .04))
    z[10:18]*=np.exp(rng.uniform(-1.,1.,8)*(.125 if hot else .075))
    z[18]+=rng.uniform(-.4,.4)
    if hot:
        # Include an unoptimized, randomly substituted pair from the Abbe chart.
        a=prefixes(z,6,'mahal',keep=g)
        for i in rng.choice(6,size=2,replace=False):g[i]=a[i][rng.integers(1,6)]
        z[19:]=catalog()[0][g].T.ravel()
    require(inside(unpack(z,True)),'invalid perturbed template')
    actual(z,g)
    return dict(z=z,ids=g,sign=s,f=spec,seed=seed,index=j,mode=mode)
def legacy(z,f,guard,cap,fast=False):
    # DG04 relaxation, DG05 row 2, DG06 feedback variant 3.
    # fast substitutes the new rule and reduces the max steps to fit the cap.
    e,rim=('5c',5) if fast else ('k5',9)
    L=Ledger(cap,guard,f=f,free=True,beta=.15,cylinder=True)
    out=L.fit(z,70 if fast else 105,e,rim,.008,model=glass(),tag='legacy relax')
    if not out or 'z' not in out:return L.finish()
    C=L.tangent(out['z'],e,rim)
    if C is None:return L.finish()
    t=process_time()
    idx=prefixes(C.z,10,'mahal',1.,1.4)
    model=C.model(idx,.00035)
    rows,info=rank(C,idx,model,k=8,iterations=2,limit=2,kind='power')
    L.decisions.append(dict(**L.checkpoint(),stage='legacy projection',choices=rows,cpu_projection=process_time()-t))
    if not rows:return L.finish()
    ids=rows[0]['ids']
    a=L.fit(rows[0]['z'],42 if fast else 65,e,rim,.008,tag='legacy true')
    L.beta=.025
    if a and 'z' in a:
        v=L.fit(a['z'],22 if fast else 42,e,rim,.004,tag='legacy refit')
        if v and 'z' in v:L.take(L.score(v['z'],ids))
        if L.best is None:L.take(L.score(a['z'],ids))
        if L.best is not None:
            feedback(L,method='legacy',which=e,rim=rim,steps=29 if fast else 46,rounds=8,mu=.004,full_polish=fast)
    return L.finish()

def common_project(L,v,how='elastic',n=26,steps=21,which='5c',rounds=12,polish=True,
                   reset=False,weights=WEIGHTS,near_init=False):
    if v is None:return
    seen=set();C=None;offset=0
    for i in range(rounds):
        if not L.available(1500,900):break
        g=L.best['ids'] if L.best else None
        start=L.best['z'] if L.best else v
        if C is None:
            C=local_model(L,start,which)
            if reset:offset=0
        if C is None:break
        mode=how if g is not None or how!='single' else ('near' if near_init and i==0 else 'elastic')
        # If the initial nearest projection fails, keep the algorithm single-slot
        # by trying alternate single replacements about its nominal assignment.
        if g is None and how=='single' and near_init and i:
            mode='single';g=glass().nearest(v)
        d,t=weights[offset%len(weights)]
        r=prices(L,C,seen,d,t,g,how=mode,keep=1,k=16 if mode=='single' else 6)
        offset+=1
        if not r:continue
        ids=r[0]['ids'];seen.add(key(ids))
        if try_one(L,r[0]['z'],ids,steps if L.best else n,which,mu=.002):
            C=None
    if polish and L.best is not None and L.available(900,500):
        try_one(L,L.best['z'],L.best['ids'],30,'7b',9,.0008,True,'polish')

def simple(z,f,guard,cap,method='elastic',shop=None,beta=.07,lat=.6,start_beta=.02,steps=64,
           alpha=0.,lsteps=23,unlock=RELAX,first='5c',reset=False,**kw):
    if method.startswith('legacy'):return legacy(z,f,guard,cap,method=='legacy_fast')
    if method=='cold':
        return standard(z,f,guard,cap,beta=.055,shop=shop,steps=85,iterations=28)
    def finish(L,v):
        if method=='race':race(L,v,batch=5,firstn=26,after=7,hold=2,**kw)
        else:
            mode='single' if method=='near' else method
            common_project(L,v,mode,reset=reset,near_init=method=='near',**kw)
    return image(z,f,guard,cap,beta,lat,shop,start_beta,0.,alpha,method,steps,lsteps,first,
                 unlock=unlock,commit=finish)
def run_development():
    root=DATA/'DG22';guard=Guard(root)
    cap=Cap(64000,43000,2.)
    configs=[('legacy_fast',{}),('cold',{}),('near',{}),('single',{}),('free',{}),
             ('elastic',{}),('race',{}),('elastic',dict(alpha=.08)),('race',dict(alpha=.08))]
    # Development only. No prespecified inference, no holdout seeds.
    for j in range(10):
        s=generate(26122622,j,mode='nominal' if j<6 else 'stress')
        for k,(mode,settings) in enumerate(configs):
            i=j*len(configs)+k;p=root/f'trial_{i}.json'
            if p.exists():continue
            try:t=simple(s['z'],s['f'],guard,cap,mode,**settings)
            except (ArithmeticError,np.linalg.LinAlgError,ValueError) as ex:
                print(i,mode,type(ex),ex,flush=True);raise
            t.update(method=mode,start=s['z'],draw=s,config=settings)
            save(p,t);show((j,k,mode),t);guard.tick(i+1,10*len(configs))
    export(root)
if __name__=='__main__':run_development()
