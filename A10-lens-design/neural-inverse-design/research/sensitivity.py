"""Post hoc uncertainty and a constraint tolerance check. Do not overwrite D05."""
from design import *
out=here/'results/D05'
pairs=[json.loads((out/f'{i}.json').read_text()) for i in range(301,331)]
for m in ['100','200']:
    d=np.array([[a['0']['dense'][m][k]-a['1']['dense'][m][k] for k in ['mean_um','worst_um','mean_area']] for a in pairs])
    print(m,'bootstrap intervals for paired median differences, mean RMS / worst RMS / area')
    print(np.quantile(np.median(np.random.default_rng(11).choice(d,(10000,30),axis=0),axis=1),[.025,.975],axis=0))
rows=[dict(lens=ref.tolist(),loss=score(ref,ref)['loss'])]
for p in pairs:
    # Match D02–03 edge tolerance, retaining strict EFL.
    origin=np.asarray(p['origin'])
    for r in sorted(p['0']['history'],key=lambda r:r['cost']):
        a=chart(r['x'],0,0,origin)
        g=geometry(a)
        if g['min_edge_mm']>=.02-1e-8 and abs(g['efl_mm']-efl)<=.05:
            rows.append(dict(lens=a.tolist(),loss=score(a,ref)['loss']))
            break
assert len(rows)==31
(out/'relaxed.json').write_text(json.dumps(dict(history=rows,pool=[],steps=500)))
diff=np.array([r['loss']-p['1']['loss'] for r,p in zip(rows[1:],pairs)])
print('relaxed J wins',sum(diff>1e-7),'median',np.median(diff),'changed',sum(r['loss']!=p['0']['loss'] for r,p in zip(rows[1:],pairs)))
