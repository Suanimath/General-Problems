"""Sanity checks on signs, dual stationarity and independent directional derivatives."""
from s4_lagrange import *

def selftest():
    rng=np.random.default_rng(123954)
    err=[]
    for k in range(22):
        n,m=21,90
        a=rng.normal(size=(n,n));H=a.T@a+np.eye(n)*.15
        A=rng.normal(size=(m,n));best=rng.normal(size=n)
        lam=np.zeros(m);act=rng.choice(m,1+k%15,replace=False);lam[act]=rng.uniform(.01,2.,len(act))
        s=rng.uniform(.05,1.,size=m);s[act]=0.
        c=A.T@lam-H@best;g=s-A@best
        d,u,diag=qp(H,c,g,A,report=True)
        err.append([max(abs(d-best)),max(abs(u-lam)),diag['stationarity'],abs(diag['minimum']),diag['complementarity']])
    assert max(np.max(err,axis=0))<3.e-7
    print('known primal and dual',np.max(err,axis=0))
    return np.max(err,axis=0).tolist()

def prices(job,x,n=8,m=10):
    r,g,M=state(job,x,n,m,256)
    cols=np.delete(np.arange(33),job.zero)
    gram=(r.j.T@r.j)*.25;grad=(r.v@r.j)*.25
    act=np.flatnonzero(g.v<1.e-7)
    m,res=nnls(g.j[act][:,cols].T,grad[cols]) if len(act)else(np.empty(0),np.linalg.norm(grad[cols]))
    lag=grad-m@g.j[act]
    names_all=labels(job)
    table=[dict(name=names_all[j],s=float(g.v[j]),mu=float(u))for j,u in zip(act,m)]
    Q=gram[np.ix_(cols,cols)]+np.diag(1.e-8/SCALES[cols]**2)
    d,nu,a=qp(Q,grad[cols],g.v,g.j[:,cols],report=True)
    print('S',val(r),'minimum',g.v.min(),'res',res,'grad',np.linalg.norm(grad[cols]),'prices',[(u['name'],round(u['mu'],10))for u in table],flush=True)
    print('normal step',max(abs(d)),'Lagrange price of focal length, f/#',lag[33:35],a)
    return dict(estimate=val(r),min_slack=float(min(g.v)),KKT_norm=float(res),grad_norm=float(np.linalg.norm(grad[cols])),
        active=table,complementarity=float(np.max(abs(g.v[act]*m),initial=0.)),
        E_derivative=float(lag[33]),F_derivative=float(lag[34]),linearized_qp=a,
        dM_degrees=lag[35:].reshape(-1,3).tolist())

def validate(key,tag):
    checks=selftest()
    job,x=setup(key,fix=[True]*8,gridstep=.125)
    r,g,M=state(job,x,6,7,256)
    tests=[]
    rng=np.random.default_rng(2891704)
    for kind in ('geometry','material','combined'):
        u=rng.normal(size=len(x));u[33:35]=0.
        if kind=='geometry':u[35:]=0.
        if kind=='material':u[:35]=0.
        u/=np.linalg.norm(u)
        h=2.e-6
        a,b,_=job.evaluate(x+h*u,6,7)
        c,d,_=job.evaluate(x-h*u,6,7)
        slope=float(.25*r.v@(r.j@u));emp=(val(a)-val(c))/(2*h)
        e=abs(slope-emp)/(1.e-7+abs(slope))
        err=np.linalg.norm((b.v-d.v)/(2*h)-g.j@u)/np.linalg.norm(g.j@u)
        print(kind,'derivative',slope,emp,e,err)
        tests.append(dict(direction=kind,analytic=slope,observed=emp,relative_error=e,relative_slack_error=err))
        assert e<.003 and err<1.e-4
    start=prices(job,x)
    series=[]
    for n,m,it in [(6,7,16),(8,10,19),(10,12,18)]:
        x=solve(job,x,n,m,it,256,marker=series)
    end=prices(job,x,10,12)
    identity=geometry(job,x)
    z=identity[:33]
    info=mtf(prescription(z,job.I,job.slot,*identity[33:]),256)
    print('score',info['score'][0],end['estimate'],'minimum travel',info['min_travel'])
    out=dict(key=key,slot=job.slot,first=start,last=end,trace=info,stages=series,checks=checks,tests=tests)
    np.savez('models/'+tag+'.npz',x=x,I=job.I,slot=job.slot)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':validate(*sys.argv[1:])

