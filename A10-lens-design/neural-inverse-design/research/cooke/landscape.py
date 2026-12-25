"""C03 deterministic batched Sobol exploration. Each output records its original index."""
import argparse,numpy as np
from scipy.stats import qmc
from collections import Counter
from common import BASE,Guard,read,save
from model import Model,make_rule
from time import perf_counter
from lm import optimize

def explore(limit=None):
    n=2**16
    seq=qmc.Sobol(5,scramble=True,seed=17803).random_base2(16)*.2-.1
    out=BASE/'data/C03'
    guard=Guard(out)
    full=Model(rule=make_rule(True))
    red=Model()
    size=512
    batches=[]
    for k in range(n//size if limit is None else limit):
        file=out/f'batch{k:03}.json'
        if not file.exists():
            start=perf_counter()
            runs=[]
            fail=Counter()
            for i in range(k*size,(k+1)*size):
                x=seq[i]
                r,_=full.evaluate(x)
                if r is None:
                    fail['trace']+=1
                elif max(abs(r))>=999:
                    fail['saturated']+=1
                else:
                    result=optimize(red,x)
                    runs.append(dict(id=i,**result))
                guard.tick(i+1,n)
            save(file,dict(screen=fail,seconds=perf_counter()-start,runs=runs))
        batches.append(read(file))
        if k%8==0: print(k,len(batches[-1]['runs']),round(batches[-1]['seconds'],3),flush=True)
        guard.tick((k+1)*size,n)
    if limit is not None:return
    runs=[r for b in batches for r in b['runs']]
    ok=[r for r in runs if r['merit'] is not None]
    inner=sorted([r for r in ok if max(abs(np.array(r['x'])))<.0999999],key=lambda r:r['merit'])
    summary=dict(**guard.metadata,n=n,seed=17803,traced=len(runs),finite=len(ok),inner=len(inner),
                 reasons=Counter(r['status'] for r in runs),screen=sum((Counter(b['screen']) for b in batches),Counter()),
                 best=min(r['merit'] for r in ok),seconds=sum(b['seconds'] for b in batches),
                 nj=sum(r['nj'] for r in runs),nr=sum(r['nr'] for r in runs))
    print(summary)
    save(out/'summary.json',summary)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--batches',type=int)
    explore(p.parse_args().batches)
