"""Conditional and marginal optical metrics for glass-mixture variance.
Every stored real candidate is independently refit after discreteness.
"""
from p4_variance import *
import contextlib,io
from pathlib import Path

def optical_metric(x,kind,power=.55):
    t=RawSlice(x,product,k=7,lam=.000035)
    J=t.J;H=t.H
    # Include near-active physical rows in the conditional metric.
    D=t.Q[:40][t.s[:40]<1.e-4]
    H=H+14.*D.T@D
    Y=t.col>=25
    A=H[~Y][:,~Y];B=H[~Y][:,Y]
    K=H[Y][:,Y]-B.T@np.linalg.solve(A,B)
    K=(K+K.T)*.5
    R=np.linalg.inv(K)
    weights=[]
    for j in range(6):
        w=slice(j*3,j*3+3)
        L=K[w,w] if kind=='conditional' else np.linalg.inv(R[w,w])
        a,u=np.linalg.eigh(L)
        assert min(a)>0.
        Q=(u*a**power)@u.T
        weights.append(Q*(3./np.trace(Q)))
    return np.array(weights)
def trials(tag,nt='36',seed='1187',setname='mixed',level='7'):
    start=time.monotonic();rng=np.random.default_rng(int(seed))
    assert not Path('models/'+tag+'.npz').exists()
    anchors=['p4Long:'+str(i)for i in [1,2,3,4,5,7,8,10,12,15]]
    after=['p4nAfter:'+str(i)for i in [0,1,2,4,5,7,10,12,16,19]]
    roots=anchors+after if setname=='mixed'else(after if setname=='after'else anchors)
    candidates={};log=[]
    for step in range(int(nt)):
        if step%len(roots)==0:rng.shuffle(roots)
        name=roots[step%len(roots)]
        x,I=load_root(name)
        kind=['conditional','marginal','diagonal','marginal','diagonal','conditional'][step%6]
        if kind=='diagonal':
            weight=np.tile(metric('secondary'),(6,1))*np.exp(rng.normal(0,.41,size=(6,3)))
        else:
            weight=optical_metric(x,kind,float(rng.uniform(.31,.85)))
            z=np.diag(metric('secondary')**2)
            b=float(rng.uniform(.23,.85))
            weight=b*weight+(1.-b)*z
        m=Lift(product,weight)

        m.scale=np.exp(rng.normal(0,.74,size=6))
        seq=np.geomspace(10.**rng.uniform(-4.55,-3.2),5.,int(rng.integers(12,18)))
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                real,hist,X,ids,group=anneal(x,m,seq,None,int(level),cycles=19)
        except (ArithmeticError,ValueError,TypeError,np.linalg.LinAlgError)as err:
            print('failure',step,name,str(err)[:88],flush=True)
            log.append(dict(step=step,root=name,kind=kind,failure=str(err)[:88]))
            continue
        for u,(c,y)in real.items():
            if u not in candidates or candidates[u][0]>c:candidates[u]=(c,y,step)
        data=dict(step=step,root=name,kind=kind,weight=weight.tolist(),scale=m.scale.tolist(),
            path=hist,sequence=seq.tolist(),best_here=min((v[0]for v in real.values()),default=None))
        log.append(data)
        order=sorted(candidates,key=lambda u:candidates[u][0])
        if order:
            print('batch',step,name,kind,len(order),data['best_here'],candidates[order[0]][0],round(time.monotonic()-start,2),flush=True)
            np.savez('models/'+tag+'.npz',I=order,x=[candidates[u][1]for u in order],c=[candidates[u][0]for u in order],
                     step=[candidates[u][2]for u in order])
        save('runs/'+tag+'_metrics.json',dict(seed=int(seed),nt=int(nt),level=level,history=log))
if __name__=='__main__':trials(*sys.argv[1:])

