"""Lock file-based scores of preselected GPU winners, without substitution."""
from r3_compare import *


def run(tag='r3compact'):
    data=np.load('models/'+tag+'.npz')
    src=json.loads(Path('runs/'+tag+'.json').read_text())
    arms=src['rows'];B=src['count']
    results=[]; cache={}
    for a,row in enumerate(src['per_run']):
        assert data['probes'][a]==row['steps']
        for j,(r,conf) in enumerate(zip(row['stats'], arms,strict=True)):
            item=dict(steps=row['steps'],anchor=conf['source'],method=conf['method'],
                    front=conf['labels'],reverse=conf['reverse'],**r)
            results.append(item)
            sl=np.arange(j*B,(j+1)*B)
            ids=data['i'][sl]
            assert [[names[k]for k in t]for t in ids]==conf['input_ids']
            assert np.all(data['s'][sl]==10) and np.all(data['z'][a,sl,8]==src['efl']-100.)
            keep=sl[data['v'][a,sl]<=0.]
            assert len(keep)==r['eligible_native']
            if not len(keep):
                assert r['index'] is None
                item.update(ok=False,violations=['no feasible candidate'])
                continue
            m=keep[np.argmin(data['rms'][a,keep])]
            assert m==r['index'] and data['rms'][a,m]==r['gpu_rms']
            z=data['z'][a,m];i=data['i'][m];s=data['s'][m]
            key=tuple(i)+tuple(z)
            if key not in cache:
                name=tag+'_p'+str(a)+'_'+str(j)
                save(name,z,i,s,5,0.)
                export(name)
                d=json.loads(Path('models/'+name+'.report.json').read_text())
                out=dict(name=name,ok=d['eligible'],score=d['score'],violations=d['violations'])
                assert d['official']
                if d['eligible']:
                    audit(name)
                    q=json.loads(Path('runs/independent_'+name+'.json').read_text())
                    out.update(epd=q['EPD_mm'],efl=q['EFL_mm'],delta=q['delta'],score_independent=q['independent_score'])
                    assert abs(q['EPD_mm']-12.5)<1.e-10 and abs(q['EFL_mm']-src['efl'])<1.e-9
                    assert abs(r['gpu_rms']-20.*d['score']**.5)<1.e-7
                cache[key]=out
            item.update(cache[key])
        Path('runs/'+tag+'_official.json').write_text(json.dumps(results,indent=2)+'\n')
        print('completed steps',row['steps'],'official files',len(cache))
    print(tag,'verified',len(cache),'rows',len(results),'eligible',sum(t['ok']for t in results))
    print('max delta',max(abs(t['score']-t['score_independent'])for t in results if t['ok']))


if __name__=='__main__':run(*sys.argv[1:])
