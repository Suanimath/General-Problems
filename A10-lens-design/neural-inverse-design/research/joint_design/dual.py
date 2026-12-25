"""J17. A two-coordinate dual lower bound for joint glass and bounded shape.

The additive optical columns are local predictions. All bounds apply to
the specified finite, damped, linearized model, never the real objective.
"""
from feedback import *

from box_price import Mixed

def build(z,sets_ids,spec=BASE_SPEC,beta=1.,mode='anchored',ridge=.008,trust_scale=0.,cache=None,clip=False):
    e=color_rule(tuple(spec))
    r,J,meta=cache if cache is not None else e.evaluate(z,True,beta)
    choices=[model().index[i] for i in sets_ids]
    U,S=switch_responses(z,choices,e,r,J,beta,mode,clip=clip)
    lo,hi=limits(np.sign(z[:8]))
    return Mixed(J[:,:19],r,U,S,lo-z[:19],hi-z[:19],ridge,geom_scale(z,trust_scale))

def check_small(z,guard,mode='anchored'):
    ids=sets(z,width=3,pool=4.)
    M=build(z,ids,mode=mode)
    row,record=M.optimize(rounds=3,k=3)
    n=M.A.shape[1]
    a=np.vstack([M.A,M.ridge*np.eye(n)])
    # Independent BVLS, in a 19 by 19 orthogonal compression of the same LS.
    Q,R=np.linalg.qr(a,mode='reduced')
    b1=M.anchor_dual()
    rng=np.random.default_rng(762)
    dual=[np.zeros(n),b1,row['b'],rng.normal(0.,1.e-4,n)]
    costs=[];bounds=[];strong=[]
    choices=np.array(list(product(range(3),repeat=6)))
    for j,ix in enumerate(choices):
        v=M.r+stack_choice(M.U,ix)
        w=stack_choice(M.S,ix)
        sub=lsq_linear(R,-Q[:len(v)].T@v,bounds=(M.low-w,M.high-w),method='bvls',tol=1.e-12)
        y=sub.x
        r=v+M.A@y
        cost=r@r+M.ridge**2*(y@y)
        costs.append(cost)
        bounds.append([M.bound(ix,b) for b in dual])
        if j%25==0:
            s=M.solve(ix)
            strong.append([j,cost,s['upper'],M.bound(ix,s['b'])])
            guard.tick(0,1)
    costs=np.array(costs);bounds=np.array(bounds);strong=np.array(strong)
    errors=[]
    for j,b in enumerate(dual):
        a,v=M.query(b,10)
        truth=np.sort(bounds[:,j])[:10]
        errors.append(max(np.max(abs(truth-v)),max(abs(M.bound(u,b)-s) for u,s in zip(a,v))))
    upper=record['upper'];low=record['lower']
    info=dict(ids=ids,mode=mode,result=row,proof=record,all_costs=costs,brute=costs.min(),best=choices[np.argmin(costs)],
          positive_violation=max(0.,np.max(bounds-costs[:,None])),strong=strong,join_errors=errors,
          strong_error=np.max(abs(strong[:,1:]-strong[:,1:2])),
          list_check=max(0.,low-min(costs),min(costs)-upper))
    return info
def run():
    root=DATA/'J17';guard=Guard(root)
    for j,name in enumerate(['4_correct_anchored','6_correct_abbe','4_correct_near','6_correct_anchored']):
        f=root/f'small_{j}.json'
        if f.exists():continue
        a=read(DATA/f'J15/{name}.json');z=np.array(a['fit']['z'])
        t=process_time()
        rep=check_small(z,guard)
        rep.update(cpu=process_time()-t,name=name)
        save(f,rep)
        print(j,rep['brute'],rep['proof']['gap'],rep['proof']['evaluated'],rep['strong_error'],max(rep['join_errors']),flush=True)
        require(max(rep['positive_violation'],rep['strong_error'],rep['list_check'],*rep['join_errors'])<1.e-8,'dual check')
        guard.tick(j+1,4)
if __name__=='__main__':run()

