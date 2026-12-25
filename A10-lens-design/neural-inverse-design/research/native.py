from design import *
from scipy.optimize import NonlinearConstraint
out=here/'results/D04'
out.mkdir(exist_ok=True)
start=time.perf_counter()
rows=[dict(lens=ref.tolist(),loss=score(ref,ref)['loss'])]
def constraints(x):
    a=chart(x,0,0,origin)
    r=np.minimum(a[:-1,3],a[1:,3])
    def sag(c):
        return c*r*r/(1+np.sqrt(1-(c*r)**2))
    e=a[:-1,1]+sag(a[1:,0])-sag(a[:-1,0])
    df=geometry(a)['efl_mm']-efl
    return 100*np.r_[e-.02,.05-df,.05+df]
def obj(x):
    s=score(chart(x,0,0,origin),ref,fold=True)
    value=s['loss']+weight*max(f['rms_um'] or 1e6 for f in s['fields'])**2
    hist.append(dict(x=x.tolist(),cost=value,min_slack=min(constraints(x))))
    return value
def native(starting,coef=2e-6):
        global origin,weight,hist
        origin,weight=starting,coef
        hist=[]
        t=time.perf_counter()
        res=minimize(obj,np.zeros(12),method='COBYQA',bounds=[(-10,10)]*12,
            constraints=NonlinearConstraint(constraints,0,np.inf),
            options=dict(maxfev=120,initial_tr_radius=1.,final_tr_radius=.001))
        best=min((r for r in hist if r['min_slack']>=0),key=lambda r:r['cost'])
        a=chart(best['x'],0,0,origin)
        dt=time.perf_counter()-t
        assert geometry(a)['max_curvature']<=.08
        data=dict(history=hist,seconds=dt,lens=a.tolist(),geometry=geometry(a),
                  loss=score(a,ref)['loss'],dense=dense(a,ref))
        return data
if __name__=='__main__':
    for seed in range(201,231):
        check(out,seed-201,30,time.perf_counter()-start)
        p=json.loads((out.parent/f'D03/{seed}.json').read_text())
        origin=np.array(p['origin'])
        path=out/f'{seed}.json'
        if not path.exists():
            data=native(origin)
            path.with_suffix('.tmp').write_text(json.dumps(data,allow_nan=False))
            path.with_suffix('.tmp').replace(path)
        b=json.loads(path.read_text())
        rows.append(dict(lens=b['lens'],loss=b['loss']))
    (out/'archive.json').write_text(json.dumps(dict(history=rows,pool=[],steps=500)))
    check(out,30,30,time.perf_counter()-start)
