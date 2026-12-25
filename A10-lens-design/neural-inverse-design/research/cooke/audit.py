"""C01. Cross-check with upstream and five-point finite differences."""
import numpy as np
from common import BASE,read,save,Guard
from model import Model,make_rule
from upstream import make,check,residual,START
def relative(x,y):
    return np.max(abs(x-y))/max(1.,np.max(abs(y)))
def fd(fun,x,h):
    def partial(u):
        return (8*(fun(x+u)-fun(x-u))+fun(x-2*u)-fun(x+2*u))/(12*h)
    return np.array([partial(u) for u in h*np.eye(len(x))]).T
def audit():
    check()
    out=BASE/'data/C01'
    guard=Guard(out)
    full=Model(rule=make_rule(True))
    red=Model()
    opt=make()
    xlist=[START]+read(BASE/'data/C00/starts.json')['starts']+[read(p)['run']['x'] for p in sorted((BASE/'data/C00').glob('run*.json'))]
    results=[]
    for i,X in enumerate(xlist):
        x=np.array(X)
        ref=residual(opt,x)
        val=ref@ref
        r,j=full.evaluate(x,True)
        rr,jr=red.evaluate(x,True)
        row=dict(i=i,external=val,valid=r is not None and rr is not None)
        if row['valid']:
            row.update(error_r=relative(r,ref),error_phi=abs(red.phi(x)-val)/max(1.,val),
                       error_gradient=relative(jr.T@rr,j.T@r),error_metric=relative(jr.T@jr,j.T@j))
            try:
                finite=fd(lambda v:full.evaluate(v)[0],x,2.e-7)
                row['error_j']=max(relative(u,v) for u,v in zip(j.T,finite.T))
            except (ValueError,TypeError):
                row['error_j']=None
        results.append(row)
        guard.tick(i+1,len(xlist))
    save(out/'checks.json',results)
    summary=dict(**guard.metadata,n=len(xlist),excluded=[r['i'] for r in results if not r['valid']])
    for k in ('error_r','error_phi','error_gradient','error_metric','error_j'):
        y=[r[k] for r in results if r.get(k) is not None]
        summary[k]=dict(n=len(y),median=np.median(y),p99=np.quantile(y,.99),maximum=max(y),
                        over=[r['i'] for r in results if r.get(k) is not None and r[k]>(1e-5 if k=='error_j' else 1e-8)])
    print(summary)
    save(out/'summary.json',summary)
if __name__=='__main__': audit()
