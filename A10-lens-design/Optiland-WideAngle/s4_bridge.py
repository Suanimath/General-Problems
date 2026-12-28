"""Transport geometry along a spectral/absorption homotopy, then re-fit at
the exact catalogue endpoint.  The scaled QP is solved with multipliers for
the inequalities, also when new mechanical contacts appear.  Intermediate
fictional media are used only for continuation.
"""
from s4_real import *
from contextlib import redirect_stdout
from io import StringIO

def anchor(tag,d,stepsize=.5):
    base=d['base']
    if len(base)==83:base=base[:59]
    seed=np.load('models/'+str(d['source'])+'.npz')
    ref=str(d['ref'])
    job,x=setup(ref,fix=[True]*8,gridstep=stepsize,I=seed['I'],X=base)
    y=np.r_[x,alpha[job.I].ravel()]
    r,g,M=state(job,y,4,5)
    assert np.isfinite(r.v).all()
    return job,y,(r,g),ref

def connect(refjob,y,pair,ids,parts=6,damping=1.e-6):
    # The previous endpoint was measured on the discrete FFT lattice.
    # The continuation starts on the same continuous overlap as pair.
    os.environ['WIDE_DISCRETE']='0'
    target=np.r_[coords[ids].ravel(),alpha[ids].ravel()]
    cols=np.delete(np.arange(33),refjob.zero)
    reg=1./SCALES[cols]**2
    w=y.copy()
    r,g=pair
    a=0.
    delta=1./parts
    trace=[];evals=0
    for iteration in range(5*parts+6):
        b=min(1.,a+delta)
        u=target if b>=1. else (1.-b)*y[35:]+b*target
        stepsize=u-w[35:]
        J=r.j[:,cols]
        J0=r.j[:,35:]
        # As the material increment goes to zero, cancel the initial
        # optical force. Otherwise a coarse-grid shift persists no matter
        # how many times the material step is halved.
        rhs=min(1.,max(.08,3*(b-a)))*r.v+J0@stepsize
        v=g.v+g.j[:,35:]@stepsize
        Q=.25*(J.T@J)+np.diag(damping*reg)
        d,mu=qp(Q,.25*rhs@J,v,g.j[:,cols])
        candidate=w.copy()
        candidate[cols]+=d
        candidate[35:]=u
        evals+=1
        try:
            R,G1,_=refjob.evaluate(candidate,4,5)
            ok=(np.isfinite(R.v).all() and val(R)<max(.0055,1.5*val(r))
                and min(G1.v)>-.1 and max(abs(d)/SCALES[cols])<.62)
        except (ValueError,ArithmeticError):
            ok=False
        if os.getenv('S4_BRIDGE_TRACE'):
            print('line',iteration,a,b,ok,max(abs(d)/SCALES[cols]),val(R) if 'R' in locals() else -1.,
                  min(G1.v) if 'G1' in locals() else -1.,flush=True)
        if ok:
            a=b;w=candidate;r=R;g=G1
            trace.append([a,val(r),min(g.v),float(np.linalg.norm(d)),int((mu>0.).sum())])
            if a>=1.:break
            if val(r)<.00402 and min(g.v)>-.03:delta=min(delta*1.4,1./parts)
            elif val(r)>.00412:delta*=.8
        else:
            delta*=.5
            if delta<.0012:return None
    if a<1.:return None
    assert np.array_equal(w[35:],target)
    return unpack(w,ids),trace,evals


def shoot(tag,rows,key,parts='6',mode='fast'):
    params=np.load('models/'+tag+'.npz')
    refjob,y,pair,ref=anchor(tag,params)
    if ':' in rows:
        indices=range(*map(int,rows.split(':')))
    else:indices=list(map(int,rows.split(',')))
    print('base',ref,val(pair[0]),min(pair[1].v),flush=True)
    start=time.monotonic()
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        for idx in indices:
            ids=params['I'][idx]
            out=key+'i'+str(idx)
            record=Path('runs/'+out+'.json')
            if record.exists():continue
            try:
                test=connect(refjob,y,pair,ids,int(parts))
                if test is None:
                    print('skipped',out,'path',flush=True);continue
                z,trace,ev=test
                task,x=setup_real(ref,z,ids,step=.5)
                r,g,_=state(task,x,4,5)
                assert abs(val(r)-trace[-1][1])<1.e-11 and abs(min(g.v)-trace[-1][2])<1.e-8, (val(r),min(g.v),trace[-1])
                stages=[]
                phases=[(4,5,15,0),(5,6,10,0)] if mode=='fast' else [(4,5,20,0),(6,7,16,256)]
                with redirect_stdout(StringIO()):
                    for n,m,it,disk in phases:
                        x=solve(task,x,n,m,it,disk,marker=stages,lm=1.e-6)
                r,g,M=state(task,x,6,7,256)
                score=val(r)
                result=dict(tag=tag,index=idx,source=ref,z=x[:33].tolist(),slot=task.slot,I=ids.tolist(),ids=[names[j]for j in ids],
                    efl=x[33],fno=x[34],proxy=score,slack=float(g.v.min()),stages=stages,path=trace,calls=ev)
                record.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
                print('END',out,round(score,12),len(trace),ev,round(min(g.v),11),round(time.monotonic()-start,2),flush=True)
            except (ValueError,ArithmeticError) as exc:print('failed',out,exc,flush=True)
if __name__=='__main__':shoot(*sys.argv[1:])

