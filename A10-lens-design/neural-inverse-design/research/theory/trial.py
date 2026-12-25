import sys,json,time,resource
from pathlib import Path
sys.path.insert(0,'..')
from design import ref,chart,score,geometry,dense,minimize,efl
from optical import np,Chart
def run(origin,mode):
    t=time.perf_counter()
    f=Chart(origin,'C' if mode in 'DE' else mode)
    from metric import adapt
    metrics=adapt(f,ref,mode) if mode in 'DE' else {}
    hist=[]
    def obj(x):
        a=f(x)
        g=geometry(a)
        v=max(0.,.02-g['min_edge_mm'],g['max_curvature']-.08,
              abs(a[:,0]-origin[:,0]).max()-.001-1e-14)
        if v: value=100+v
        else:
            s=score(a,ref,fold=True)
            value=s['loss']+4e-6*max(q['rms_um'] or 1e6 for q in s['fields'])**2
        hist.append(dict(x=x.tolist(),value=value,violation=v))
        return value
    minimize(obj,np.zeros(8),method='COBYQA',options=dict(maxfev=116 if metrics else 120,initial_tr_radius=1.,final_tr_radius=.001))
    a=f(min((r for r in hist if not r['violation']),key=lambda r:r['value'])['x'])
    dt=time.perf_counter()-t
    assert abs(geometry(a)['efl_mm']-efl)<1e-9
    return dict(metric=metrics,pair=f.pair,cond=np.linalg.cond(f.jac),seconds=dt,history=hist,lens=a.tolist(),
                loss=score(a,ref)['loss'],geom=geometry(a),dense=dense(a,ref))

def experiment(path,modes,seeds):
    start=time.perf_counter()
    path.mkdir(exist_ok=True)
    archive=[dict(lens=ref.tolist(),loss=score(ref,ref)['loss'])]
    for seed in seeds:
        p=path/f'{seed}.json'
        if not p.exists():
            origin=chart(np.random.default_rng(seed).uniform(-.5,.5,8),1,1,gap=.03)
            order=modes[seed%len(modes):]+modes[:seed%len(modes)]
            data={m:run(origin,m) for m in order}
            data['origin']=origin.tolist()
            p.with_suffix('.tmp').write_text(json.dumps(data,allow_nan=False))
            p.with_suffix('.tmp').replace(p)
        data=json.loads(p.read_text())
        for m in modes:
            r=data[m]
            archive.append({k:r[k] for k in ['lens','loss']})
            v=r['dense']['200']
            print(seed,m,*[round(float(x),6) for x in (r['cond'],r['loss'],v['mean_um'],v['worst_um'],v['mean_area'])],sum(x['violation']>0 for x in r['history']))
    (path/'archive.json').write_text(json.dumps(dict(history=archive,pool=[],steps=500)))
    print('seconds, peak KiB',time.perf_counter()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__': experiment(Path('T02'),'ABC',range(401,406))
