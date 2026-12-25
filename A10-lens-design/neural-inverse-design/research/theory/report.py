from trial import *
for folder in ['T02','T03','T04','T05','T06']:
    p=Path(folder)
    rows=[(q.name,json.loads(q.read_text())) for q in sorted(p.glob('???.json'))]
    print(folder)
    if folder in ['T02','T03']:
        for key in ('ABC' if folder=='T02' else 'ACDE'):
            a=[d[key] for n,d in rows]
            print(key,'median physical kappa, J, mean, worst, area',np.median([[r['cond'],r['loss'],*[r['dense']['200'][k] for k in ('mean_um','worst_um','mean_area')]] for r in a],0))
        continue
    pairs=[(json.loads((Path('../results/D05')/n).read_text())['1'],d) for n,d in rows if d['status']=='descent']
    if not pairs: continue
    if (p/'archive.replay.json').exists():
        vals=json.loads((p/'archive.replay.json').read_text())
        assert len(vals)==1+2*len(pairs) and max(r['error'] for r in vals)<1e-8
        diff=np.array([a['loss']-b['loss'] for a,b in zip(vals[1::2],vals[2::2])])
        print('replay wins, min, median',sum(diff>1e-7),diff.min(),np.median(diff))
    for m in ['100','200']:
        d=np.array([[a['dense'][m][k]-b['dense'][m][k] for k in ('mean_um','worst_um','mean_area')] for a,b in pairs])
        joint=[x>0 and y>0 and z<=.005*a['dense'][m]['mean_area'] for (x,y,z),(a,b) in zip(d,pairs)]
        print(m,'median gain mean/worst/area loss',np.median(d,0),'counts',(d>0).sum(0),'joint',sum(joint))
    if folder=='T05':
        v=np.array([[r['margin'],r['initial'][1]-r['worst'],r['trials'][-1]['step']] for a,r in pairs])
        print('margin, four-field gain, step, min median max',np.quantile(v,[0,.5,1],axis=0))
