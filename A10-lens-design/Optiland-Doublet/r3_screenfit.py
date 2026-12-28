"""Compare standard and compressed refinement after the frozen ranking.
No CPython optimizer. All starts, including failing rays, have the same grid
schedule within each comparison. Scores for publication require re-evaluation.
"""
from r3_residual import *
from r3_exchange import Batch
from base import load


class Frozen:
    def __init__(self,zy,ii):
        self.z=zy
        self.pairs=ii
    def start(self,p):
        assert np.array_equal(p,self.pairs[:len(p)])
        return cp.asarray(self.z[None,:len(p)]),None
    def rank(self,tag):
        return Batch.rank(self,self.pairs,np.arange(len(self.pairs)),0,tag)


def schedule_cost(steps,n):
    return sum(11*count*len(grid(k)[0])*9*n for k,mu,count in steps)+len(grid(steps[-1][0])[0])*9*n


def run(tag,control=False):
    start=time.monotonic()
    stat=json.loads(Path('runs/'+tag+'.json').read_text())
    seed=np.load('models/'+tag+'_seeds.npz')
    q=np.argsort(seed['c'],kind='stable')
    z,i,s,c=[seed[x][q]for x in ('z','i','s','c')]
    assert len(z)==8192 and np.all(s==10)
    rank=Frozen(z,i).rank(tag)
    elapsed=time.monotonic()-start
    plan=budget(1125750,8)
    high=sum(plan['grid_bundles'][1:])
    labels=stat['total_forward_labels']
    adj=stat['training']['adjoint_rays']
    # Shortlist refinement uses the same number of proposals and iterations
    # between its small-budget controls, including the baseline starts.
    doc=dict(key=stat['key'],screen=tag,full_refinement=rank,full_seconds=elapsed,
            screening_forward=labels,adjoint_labels=adj,refine_forward=high,
            baseline_forward=plan['total'],total_forward=high+labels)
    print('total forward',high+labels,'reverse',adj,'vs',plan['total'])
    Path('runs/'+tag+'_fit.json').write_text(json.dumps(doc,indent=2)+'\n')


def few(tag,reference,n=8):
    data=json.loads(Path('runs/'+tag+'.json').read_text())
    src=data['key']
    prev=json.loads(Path('runs/'+reference+'.json').read_text())
    assert prev['source']==src and prev['sha256']==data['sha256']
    scan=np.load('runs/'+reference+'_scan.npz')
    baseline=Batch(src)
    seed=np.load('models/'+tag+'_seeds.npz')
    # Elliptic reference and action reference select using exactly the same
    # original coarse scan; implicit arm uses its already recorded real rerank.
    rows=[]
    for j in range(3):
        if j<2:
            k=np.argsort(scan['raw'][j],kind='stable')[:n]
            P=scan['pair'][k]
            z=baseline.start(P)[0][j].get()
        else:
            k=np.argsort(seed['c'],kind='stable')[:n]
            P=seed['i'][k];z=seed['z'][k]
        s=np.full(n,10,dtype=np.int32)
        steps=[(2,.8,13),(3,4.,11)]
        t0=time.monotonic()
        x,c=optimize(z,P,s,steps,EPS,ret=True)
        ix=np.argsort(c)
        dur=time.monotonic()-t0
        item=dict(arm=j,best=float(c[ix[0]]),pair=[names[a]for a in P[ix[0]]],final_seconds=dur,
            final_forward=schedule_cost(steps,n),screen_forward=prev['budget']['grid_bundles'][0]if j<2 else data['total_forward_labels'],
            adjoint_labels=0 if j<2 else data['training']['adjoint_rays'])
        rows.append(item)
        print('shortlist',tag,item)
        np.savez_compressed('models/'+tag+'_few'+str(j)+'.npz',z=x[ix],i=P[ix],s=s[ix],c=c[ix],start=z[ix],pre_ix=k[ix])
    Path('runs/'+tag+'_few.json').write_text(json.dumps(dict(n=n,steps=steps,rows=rows),indent=2)+'\n')


if __name__=='__main__':
    for name in sys.argv[1:]:
        few('r3iseries'+name,'r3exchange'+name)
        run('r3iseries'+name)
