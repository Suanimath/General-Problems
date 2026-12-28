"""Matched-budget lens fits, with fixed ray Jacobian and line-test counts.

One J call and one merit call per iteration, every arm. No ranking inside
a fit. After a rejected step the objective and Jacobian are re-evaluated,
allowing counts and early failures to be checked directly.
"""
from p4_disk import *
from q4_tune import dual
from scipy.linalg import cho_factor,cho_solve
from scipy.stats import rankdata

plans=[(7,4.,25),(13,40.,21),(14,260.,8),(16,2900.,5)]
def replay(x,plan=plans):
    calls=[];history=[]
    c=qc.geoid;diag=qc.metric[c]**2
    for level,w,n in plan:
        fun=rays(level)
        damp=.00024 if level<=7 else .000012
        acc=bad=0
        for it in range(n):
            out=fun(x,26,5)
            if out is None:return None
            Y,Gc=out;J=Y[1:][c];A=Gc[1:][c]
            old=merit(Y[0],Gc[0],w)
            H=J@J.T+np.diag(damp*diag)
            W=cho_solve(cho_factor(H,check_finite=False),np.column_stack((-J@Y[0],A)),check_finite=False)
            P=W[:,1:];u=W[:,0]
            mu=dual(A.T@P,Gc[0]+A.T@u,w**-2)
            y=x.copy();y[c]+=u+P@mu
            trial=fun(y,1,5)
            if trial is not None and merit(trial[0][0],trial[1][0],w)<old:
                x=y;acc+=1;damp=max(1.e-10,.33*damp)
            else:
                if trial is None:bad+=1
                damp=min(1.e6,6.*damp)
        r,g=fun(x,1,5)
        history.append([norm(r[0]),float(min(g[0])),math.sqrt(merit(r[0],g[0],w)),acc,bad])
        calls.append([n,n+1,fun.N*15])
    return x,history,calls
def source(j,mode,bank,p):
    I=bank['I'][j]
    if mode=='old_power':
        x=qc.baseline('f4c')[0]
        x[25:]=qc.h[I].ravel()
        return x
    if mode=='schur':
        dn=G[I].ravel()-p[0]['x'][26:]
        return direct(p[0],I,p[0]['Z']@dn)

    # A new anchor is allowed when its observed displacement from the
    # original solution reduces the required corrective change in shape.
    if mode=='switch':k=0
    elif mode=='atlas':
        L=bank['scores'][:,j]
        cost=L[:,3]+4.e-3*np.sqrt(np.maximum(0.,L[:,1])*625.)
        k=int(np.nanargmin(cost))
    elif mode.startswith('chart'):k=int(mode[5:])
    else:raise ValueError(mode)
    return direct(p[k],I,bank['dz'][k,j])
def compare(banklabel,tag,start='0',end='700',modes='old_power,schur,switch,atlas'):
    bank=dict(np.load('models/'+banklabel+'.npz'))
    p=[load_anchor(str(q))for q in bank['keys']]
    rng=np.random.default_rng(58135)
    arms=modes.split(',')
    ix=np.arange(int(start),min(len(bank['I']),int(end)))
    H=np.full((len(ix),len(arms),len(plans),5),np.nan)
    X=np.full((len(ix),len(arms),43),np.nan)
    t0=time.monotonic();T=np.zeros(len(arms));cnt=np.zeros((len(arms),len(plans),3),int)
    def checkpoint():
        np.savez_compressed('models/'+tag+'.npz',x=X,hist=H,I=bank['I'][ix],idx=ix,
                calls=cnt,cpu=T,modes=arms,bank=banklabel,plan=plans)
    for k,j in enumerate(ix):
        for a in rng.permutation(len(arms)):
            t1=time.process_time()
            z=source(j,arms[a],bank,p)
            v=replay(z)
            T[a]+=time.process_time()-t1
            if v is None:
                print('failed seed',j,arms[a],flush=True);continue
            x,U,C=v
            X[k,a]=x;H[k,a]=U;cnt[a]+=C
            assert max(abs(qc.inverse(x[25:].reshape(6,3))-G[bank['I'][j]]).ravel())<1.e-11
        if k%50==0:
            print('checkpoint',j,T.round(2),time.monotonic()-t0,flush=True)
            checkpoint()
    checkpoint()
    stats(tag)


def stats(tag):
    q=np.load('models/'+tag+'.npz');idx=q['idx'];hist=q['hist'];I=q['I']
    score=hist[:,:,-1,2];mask=np.isfinite(score).all(axis=1)
    base=qc.baseline('f4c')[1]
    results=dict(n=len(idx),complete=int(mask.sum()),same_budget=bool((q['calls']==q['calls'][0]).all()),
             plan=q['plan'].tolist(),arms={},changed=int(np.any(I!=base,axis=1).sum()))
    anchor=list(q['modes']).index('schur')
    for k,a in enumerate(q['modes']):
        modified=mask&np.any(I!=base,axis=1)
        j=np.nanargmin(np.where(modified,score[:,k],np.inf))
        diff=score[mask,k]-score[mask,anchor]
        count=q['calls'][k];n=int(mask.sum())
        results['arms'][str(a)]=dict(best=float(np.nanmin(score[:,k])),other=float(score[j,k]),other_id=desc(I[j]),
          other_index=int(idx[j]),median=float(np.nanmedian(score[:,k])),median_delta=float(np.median(diff)),
          wins=int(sum(diff< -1.e-8)),losses=int(sum(diff>1.e-8)),n=n,cpu_s=float(q['cpu'][k]),
          bad_lines=int(np.nansum(hist[:,k,:,4])),counts=count.tolist())
        print('arm',a,results['arms'][str(a)]['other'],np.median(diff),sum(diff<-1.e-8),sum(diff>1.e-8),q['cpu'][k],flush=True)
    save('runs/'+tag+'_match.json',results)
if __name__=='__main__':
    if sys.argv[1]=='run':compare(*sys.argv[2:])
    if sys.argv[1]=='stats':stats(*sys.argv[2:])

