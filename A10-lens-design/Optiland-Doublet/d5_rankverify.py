"""Response errors and physical retraces for the rear sextic.
These are diagnostics rather than entry scores.
"""
from d5_rankfit import *
import d5_principal as pr
import d4_native as rt
def diagnostic(key='d5_bestApex'):
    d=srcdata(key)
    x,i,s=load(key)
    L=G[i][None];g=normalized(x);a,p=pr.targets(d)
    goal,nom=targets(d,'match');hs=mono(x,i)
    assert abs(hs[0]-goal).max()<1.e-9
    def inspect(row,pair,mode):
        F,B,R=spectral_matrices(row,L,sensor=0.)
        z=F[0,1]
        H=B[0,:,0];r=-R[0,:,0]
        u=dict(arm=mode,z=float(z),height=H.tolist(),power=r.tolist(),geometry=row.tolist(),
              residuals=mono(row,i)[0].tolist(),focal_mm=((H/r)*d['f']).tolist())
        try:
            a,b,y=rt.trace(row,pair,10,16,32)
            u.update(score=float(a@a),slack=float(min(b)),bc=int(np.argmin(b)),d_offset=float(y[8]),focus_diff=float(y[10]))
        except ArithmeticError as e:u['trace_fails']=str(e)
        return u
    obs=[inspect(x,i,'as_built')]
    for spec in ('same','equal_height','equal_power','achrom','power','powerzero'):
        v,t,q,H,P,det=pr.ident(L,g,a,p,spec)
        y=pr.physical(L,g,v,t,q);b=recover(y,i[None],d['f'])[0]
        obs.append(inspect(b,i,spec))
    groups={}
    for arm in ('ast','pet','d','sum','mer','fc:x','fc:y','sec:x','sec:y','all'):
        ret=proposals(d,L,np.array([0]),'fixed',arm,'match')
        idx,br,Y,dev,T,_,_=ret;I=np.broadcast_to(i,(len(Y),2))
        yes=viable(Y,I,d['f']);rows=recover(Y,I,d['f'])
        record=[]
        for j,r in enumerate(rows):
            v=inspect(r,i,arm);v.update(index=int(br[j]),valid=bool(yes[j]),stored=float(np.linalg.norm(r[:6]-x[:6])))
            record.append(v)
        groups[arm]=record
    return dict(diagnostics=obs,siblings=groups)
def run(tag='d5_rankVerify',N='12500'):
    desc=diagnostic()
    print('principal',[(x['arm'],x.get('score'),x.get('slack'))for x in desc['diagnostics']],flush=True)
    print('sibling roots',[(k,len(v),sum(x['valid']for x in v))for k,v in desc['siblings'].items()],flush=True)
    d=srcdata('d5_bestApex')
    rng=np.random.default_rng(7135)
    allpairs=pairs(1);sel=rng.choice(len(allpairs),int(N),replace=False)
    I=allpairs[sel];L=G[I];f=d['f'];P=front(d,L,sel,'pert612')
    goal,nom=targets(d,'cal');K=state(L,P,goal);z=rng.uniform(-1.4,1.,len(P))
    A,V0=weighted(K,P,L,nom,f,0.)
    Y,Y0=evaluate(K,P,z);x=recover(Y,I,f)
    # Keep the analytic test away from the explicit denominators and
    # from numerically ill-defined paraxial transfer matrices.
    m=L[:,1,1];val=dotpoly(V0,z)
    ix=np.flatnonzero(np.isfinite(Y).all(1)&(abs(Y).max(1)<28.)&(abs(Y[:,4])>.2)&(abs(val)>.04))
    assert len(ix)>1000
    x=x[ix];I=I[ix];L=L[ix];z=z[ix];K=K[ix];P=P[ix]
    w=fd.forward(x,I)-fd.refs('d5_bestApex','cal')
    pred=np.column_stack([dotpoly(v[ix],z)for v in A.transpose(1,0,2)])/val[ix,None]
    err=abs(pred-w[:,2:])/(1.+abs(w[:,2:]))
    sq=abs(w[:,:2])
    print('proxy',len(K),err.max(0),'sq',sq.max(0),flush=True)
    assert np.max(err)<1.e-6 and np.max(sq)<1.e-6
    eq=optimal(K,P,L,nom,f,0.)
    derivative=dotpoly(eq,z)/val[ix]**3
    zu=z+1.e-20j
    B=np.column_stack([dotpoly(v[ix],zu)for v in A.transpose(1,0,2)])
    R=B/dotpoly(V0[ix],zu)[:,None]
    diff=abs(derivative-np.sum(R*R,axis=1).imag/1.e-20)/(1.+abs(derivative))
    print('derivative',np.quantile(diff,[.5,.99,1.]),flush=True)
    assert np.quantile(diff,.99)<1.e-8
    desc.update(trials=int(N),kept=len(ix),seed=7135,term_error=err.max(0).tolist(),sq=sq.max(0).tolist(),
                derivative=np.quantile(diff,[.5,.99,1.]).tolist())
    Path('runs/'+tag+'.json').write_text(json.dumps(desc,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
