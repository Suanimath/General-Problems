from robust import robust
from native import native
import os
from design import ref,efl,chart,solve,here,check,geometry,score,dense,np,json,time
stress=True
lo=301
out=here/'results'/('D05' if stress else 'D02')
out.mkdir(exist_ok=True)
start=time.perf_counter()
rows=[dict(lens=ref.tolist(),loss=score(ref,ref)['loss'])]
for seed in range(lo,lo+30):
    check(out,seed-lo,30,time.perf_counter()-start)
    path=out/f'{seed}.json'
    if not path.exists():
        rng=np.random.default_rng(seed)
        origin=chart(rng.uniform(-.5,.5,8),1,1,gap=.03)
        assert geometry(origin)['min_edge_mm']>=.02
        pair=dict(seed=seed,origin=origin.tolist())
        for k in ([0,1] if seed%2 else [1,0]):
            if not k:
                pair["0"]=native(origin,4e-6)
                continue
            a,info=robust(k,origin,4e-6,120)
            g=geometry(a)
            assert g['min_edge_mm']>=.02-1e-8 and abs(g['efl_mm']-efl)<=.05
            s=score(a,ref)
            t=time.perf_counter()
            d=dense(a,ref)
            pair[str(k)]=dict(lens=a.tolist(),geometry=g,loss=s['loss'],dense=d,audit_s=time.perf_counter()-t,**info)
        path.with_suffix('.tmp').write_text(json.dumps(pair,allow_nan=False))
        path.with_suffix('.tmp').replace(path)
    pair=json.loads(path.read_text())
    for k in ['0','1']:
        rows.append({q:pair[k][q] for q in ['lens','loss']})
(out/'archive.json').write_text(json.dumps(dict(history=rows,pool=[],steps=500)))
check(out,30,30,time.perf_counter()-start)
