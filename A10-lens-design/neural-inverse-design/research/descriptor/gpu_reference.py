"""CUDA replay of the *local*, four-way finite-radius reference only.

Construct the reference from the public template. No score or glass from a
previous run enters this calculation. This is not a reconstruction of 403.
"""
from argparse import ArgumentParser
from gpu_ldg import Author,load_release
from gpu_runtime import Receipt,digest
from base_dg import *
from ldg_cli import precheck
import sys

def compute(folder):
    require(os.environ.get('DG_GUARDED')=='1','use gpu_guard')
    versions=precheck(Path(os.environ['LDG']),sys.executable)
    from gpu_score import Scalar
    _,_,worker=load_release()
    rc=Receipt(folder)
    score=Scalar(rc)
    engine=Author(worker,rc,'serial',False)
    obj=score.setup(True)[0]
    q,g=obj.init_from_templates()
    q=np.array(q,dtype=np.float64)
    ids=np.array(g,dtype=int)
    require(np.array_equal(g,ids) and q.shape==(19,) and ids.shape==(6,),'release template')
    require((np.abs(q[[3,6]])>1000).all(),'two out-of-range surfaces')
    rows=[]
    for s,t in [(1,-1),(-1,1),(1,1),(-1,-1)]:
        x=q.copy()
        x[[3,6]]=np.array([s,t])*1000.
        require(inside(x),'reference in domain')
        def used(k):
            return rc.counts.get(k+'_free',{}).get('designs',0)
        b,a=used('gradient'),used('scalar')
        start=theta(x,ids)
        v=worker._run_post_optimization_from_theta(topology='double-gauss',raw_theta=start.copy(),
            max_gradient_evals=50,lbfgsb_ftol=1.e-7,lbfgsb_gtol=1.e-5)
        y=np.asarray(v['raw_theta'])
        k=used('gradient')-b;f=used('scalar')-a
        require(v['gradient_evaluations_used']==k and 0<=k<=50 and 2+2*k<=f<=3+2*k,'worker calls')
        require(np.array_equal(start[10:18],y[10:18]) and np.array_equal(start[19:],y[19:]),'retained glass and spacing')
        final=score(dict(q=y[:19],ids=ids,f=CODE_F,free=True,F=v['objective_value']))
        require(abs(final['delta'])<1.e-13 and final['feasible_box'],'official score and bounds')
        rows.append(dict(signs=[s,t],start=start,initial=v['initial_objective_value'],calls=f,gradients=k,final=final))
        print(s,t,k,f,final['F'],flush=True)
    best=min(d['final']['F']for d in rows)
    save(folder/'reference.json',dict(variants=rows,minimum=best,versions=versions,
        interpretation='Local test. Four signed replacements, released post-solver. Paper threshold not established.',
        source=digest(__file__)))
    rc.sync()

def publish(folder,out):
    from gpu_post import compact
    d=read(folder/'reference.json')
    rc=compact(folder,out)
    c=rc['counts']
    rows=d['variants']
    require(d['source']==digest(__file__) and d['minimum']==min(v['final']['F']for v in rows),'reference integrity')
    require(c['scalar_free']['designs']==sum(t['calls']for t in rows) and
            c['gradient_free']['designs']==sum(t['gradients']for t in rows),'accounting')
    require(c['author_optimize']['designs']==c['six_terms_1']['designs']==len(rows)==4,'scalar replays')
    save(out/'reference.json',d)
    print(d['minimum'],{k:r['designs']for k,r in c.items()})

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--publish',type=Path)
    args=p.parse_args()
    if args.publish:publish(args.folder,args.publish)
    else:compute(args.folder)
