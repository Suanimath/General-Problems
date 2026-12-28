"""Recheck KKT stationarity with active focal and aperture limits."""
from x4focal import *
from scipy.optimize import nnls

def prices(src,floor='.65'):
    assert src.startswith(('x4','s4'))
    cfg=json.load(open('models/'+src+'.json'))
    job,x=chart(src,float(floor),[True]*8)
    job.split_cap=True
    z,I=load(src);y=merge(np.r_[z,x[33:35]])
    job.zero=int(np.argmax(abs(y[:16])))
    r,g,M=state(job,y,8,10,256)
    labels=['center'+str(k+1)for k in range(8)]
    gaps=[k for k in range(1,8)if k!=3]
    labels+=['gap'+str(k)for k in gaps]+['edge'+str(k+1)for k in range(8)]
    labels+=['edgegap'+str(k)for k in gaps]
    labels+=['cap'+s+str(k+1)for s in '+-'for k in range(16)]+['bfd','ttl']
    labels+=['dist'+s+str(f)for s in '+-'for f in (*job.fields[1:],*job.extras)]
    labels+=['left','stop1','stop2','right','lowerE','upperE','lowerF','upperF']
    labels+=['T'+str(f)+'_'+w for f in job.fields for w in 'FdC']
    assert len(labels)==len(g.v)
    free=np.delete(np.arange(33),[6,job.zero])
    grad=.25*r.v@r.j[:,free]
    doc=dict(source=src,floor=job.floor,T_min=float(min(job.T.v)),min_g=float(min(g.v)),E=y[33],F=y[34],steps=[])
    for tol in (1.e-7,2.e-6):
        ids=np.flatnonzero(g.v<tol)
        A=g.j[ids][:,free]
        n=np.linalg.norm(A,axis=1)
        nu,err=nnls((A/n[:,None]).T,grad,maxiter=500)
        nu/=n
        weights={labels[j]:v for j,v in zip(ids,nu)if v>0.}
        e=dict(tolerance=tol,compressed=val(r),gradient=float(np.linalg.norm(grad)),kkt=float(err),prices=weights,
            complementarity=float(max(abs(g.v[ids]*nu))))
        doc['steps'].append(e)
    Path('runs/'+src+'_focalprice.json').write_text(json.dumps(doc,indent=1)+'\n')
    print(src,doc['steps'][0]['kkt'],doc['steps'][1]['kkt'],weights,flush=True)
if __name__=='__main__':
    for spec in sys.argv[1:]:prices(*spec.split(','))

