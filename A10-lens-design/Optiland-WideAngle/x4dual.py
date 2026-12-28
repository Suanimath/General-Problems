"""Material grid search in the Lagrange tangent space of each tinted branch.

This is a local model and does not certify any finite change. Only actual
catalogue assignments are emitted and all require a nonlinear re-evaluation.
"""
from x4track import *
from x4forced import positions,features,universe,constraints
from scipy.linalg import null_space
import itertools
import x4trail

def model(label,n=8,m=10):
    x,I,job=initialize(label)
    job.extras=tuple(sorted(set(np.arange(.125,30.01,.125))-set(job.fields)))
    energy(job,256,12,9)
    r,g,M=job.evaluate(x,n,m)
    col=feasible_vars(x,job.slot)
    cols=np.r_[col,np.arange(35,83)]
    mask=np.flatnonzero(g.v<2.e-6)
    grad=.25*r.v@r.j[:,cols]
    T=g.j[mask][:,cols];size=np.linalg.norm(T[:,:32],axis=1)
    lam,_=nnls((T[:,:32]/size[:,None]).T,grad[:32],maxiter=200)
    lam/=size
    keep=lam>1.e-12;mask=mask[keep];lam=lam[keep];T=T[keep];size=size[keep]
    strict=grad-lam@T
    L=labels(job)
    data=dict(label=label,values=loss(r),active=[L[k]for k in mask],multipliers=lam.tolist(),stationary=float(np.linalg.norm(strict[:32])),
         raw_norm=float(np.linalg.norm(grad[:32])),min_g=float(g.v.min()),predictions=[])
    C=T[:,:32]/size[:,None];B=T[:,32:]/size[:,None]
    assert np.linalg.matrix_rank(C)==len(C)
    U=null_space(C)
    T0=np.linalg.lstsq(C,-B,rcond=None)[0]
    J=r.j[:,cols]
    model_data=[]
    for penalty in [1.e-7,5.e-7,2.e-6]:
        H=.25*J.T@J
        H[np.arange(32),np.arange(32)]+=penalty/(S[col]**2)
        X=U.T@H[:32,:32]
        step=T0-U@np.linalg.solve(X@U,X@T0+U.T@H[:32,32:])
        twist=np.vstack((step,np.eye(48)))
        assert np.max(abs(T@twist))<1.e-8
        slope=twist.T@grad
        assert np.max(abs(slope-strict[32:]-step.T@strict[:32]))<1.e-9
        R=twist.T@H@twist
        scaled=step/S[col,None]
        projected=np.zeros((33,48));projected[col]=step
        slack=g.j[:,cols]@twist
        delicate=np.flatnonzero(g.v<.03)
        model_data.append((penalty,slope,R,projected,scaled,slack[delicate],g.v[delicate]))
    return data,I,x,model_data

def candidates(label,tag,forcing=None,flavor='near'):
    time0=time.monotonic();data,I,x,models=model(label);seen=set()
    locks={k:grey for k in np.flatnonzero(I==grey)}
    if forcing:locks.update(constraints(forcing))
    free=[i for i in range(8)if i not in locks]
    fixed=I.copy()
    for j,index in locks.items():fixed[j]=index
    library=universe[(alpha[universe].max(axis=1)<.026)|(universe==names.index('SCHOTT:SF6G05'))]
    features0=features[I]
    replacements=[j for j in range(8)if I[j]!=fixed[j]]
    start_delta=np.zeros(48);start_delta[positions]=features[fixed]-features0
    seed=np.random.default_rng(155524)
    candidates=[]
    for penalty,slope,R,projected,scaled,Q,slack in models:
        for reach,trust,price in [(1.,1.,3.e-7),(.42,.6,1.e-6),(1.9,2.,1.e-7)]:
            if flavor=='long':reach*=1.3;trust*=3.
            K=R+price*np.eye(48)
            menus={}
            for i in free:
                js=np.unique(np.r_[library,I[i]])
                p=positions[i];dv=features[js]-features0[i]
                ds=np.linalg.norm(dv[:,:3],axis=1)
                valid=(ds<reach)
                js=js[valid];dv=dv[valid]
                values=.5*np.sum(dv*(dv@K[np.ix_(p,p)]),axis=1)+dv@slope[p]
                menus[i]=(p,js,dv,values)
            def emit(index,change):
                if tuple(index)in seen or np.array_equal(index,I):return
                seen.add(tuple(index))
                proposed=projected@change
                predicted=slope@change+.5*change@R@change
                inactive=slack+Q@change
                movement=float(max(abs(scaled@change)))
                merit=float(predicted+price*.5*(change@change)+3.e-4*np.linalg.norm(np.minimum(0.,inactive))+
                    1.e-4*max(movement-trust,0.)**2)
                entry=dict(ids=index.tolist(),replacement=[(j+1,names[index[j]])for j in range(8)if index[j]!=I[j]],
                    intervention=forcing,model_penalty=penalty,score_guess=float(predicted),slope=float(slope@change),
                    motion=movement,merit=merit,min_slack=float(inactive.min()),tangent_step=proposed.tolist())
                candidates.append(entry)
            for rep in range(12):
                state=fixed.copy();delta=start_delta.copy()
                for k in range(7):
                    last=state.copy()
                    for j in seed.permutation(free):
                        p,menu,dv,u=menus[j];delta[p]=0.
                        scores=u+dv@(K[p]@delta)
                        if not forcing:
                            scores+=3.e-7*np.maximum(np.linalg.norm(dv,axis=1)-.5,0.)**2
                        if not k and not rep:
                            for i in np.argsort(scores)[:2]:
                                alt=state.copy();alt[j]=menu[i];d=delta.copy();d[p]=dv[i]
                                emit(alt,d)
                        b=np.argmin(scores)
                        state[j]=menu[b];delta[p]=dv[b]
                    if np.array_equal(last,state):break
                emit(state,delta)
            if not forcing:
                for j in free:
                    p,menu,dv,u=menus[j]
                    for i in np.argsort(u)[:6]:
                        new=I.copy();new[j]=menu[i];d=np.zeros(48);d[p]=dv[i]
                        emit(new,d)
    rows=sorted(candidates,key=lambda d:d['merit'])
    data.update(records=rows,seconds=time.monotonic()-time0,force=forcing)
    Path('runs/'+tag+'_dual.json').write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
    print(label,tag,'model',data['values'],'residual',data['stationary'],'cases',len(rows),'first',
        [(round(z['merit']*1.e6,2),round(z['motion'],2))for z in rows[:4]],flush=True)

def select(spec):
    tag,q=spec.split(':')
    doc=json.load(open('runs/'+tag+'_dual.json'));sample=doc['records'][int(q)]
    return doc['label'],np.array(sample['ids'])
def menu(arguments):
    os.environ['WIDE_DISCRETE']='0'
    for arg in arguments:
        key,dst,force,option=arg.split(',')
        assert dst.startswith('x4')
        candidates(key,dst,force or None,option)
if __name__=='__main__':menu(sys.argv[1:])
