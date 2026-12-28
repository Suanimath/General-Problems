"""Re-read every locked path endpoint and independent audit."""
from r3_glass import *
from hashlib import sha256


KEYS=['r3split0','r2flint00','r2flint01','r2finite','r3split1','r3match6_w0','r3focus']
NAMES=['gaussian','canonical','schur','axis','conic']


def one(tag,key):
    root=Path('runs')
    doc=read(root/(tag+'_paths.json'))
    raw=root/(tag+'_paths.npz')
    assert doc['sha256']==sha256(raw.read_bytes()).hexdigest()
    assert doc['starts']==512
    results=read(root/(tag+'_validated.json'))
    h=np.load(raw)
    f=load('r3focus')[1]
    records=[]
    measured=0;prev=0
    for j,v in enumerate(doc['history']):
        count=len(h['z'+str(j)])//len(doc['arms'])
        measured+=count*(v['steps']-prev)
        prev=v['steps']
        assert v['steps']==[0,4,24,47,62][j] and count==[512,512,512,64,12][j]
    for a,arm in enumerate(doc['arms']):
        assert arm['reference']==key
        row=read(root/(arm['key']+'.json'))
        z=np.load('models/'+arm['key']+'_seeds.npz')
        assert row['count']==512
        pos=np.flatnonzero((z['i']==f).all(axis=1))
        assert bool(len(pos))==row['known_pair_included']
        inc=1+int(pos[0]) if len(pos)else None
        if inc and 'incumbent_rank'in row:assert row['incumbent_rank']==inc
        item=dict(anchor=key,tag=arm['key'],arm=NAMES[arm['mode'] if arm['mode']>=0 else 2],
                size=row['size'],device=doc['device'],scheduled=measured,construction_seconds=row['seconds'],
                shared_time=bool(row.get('time_shared_with_sibling')),included_rank=inc,grades=[])
        for j in [1,2,4]:
            q=doc['history'][j]['arms'][a];index=q['best_index'];b=doc['history'][j]['steps']
            [v]=[y for y in results if y['arm']==a and y['steps']==b]
            assert v['label']==arm
            if index is None:
                assert not v['eligible'];item['grades'].append(dict(at=b,eligible=False));continue
            assert q['best_pool_rank']==v['rank']
            u=v['key'];z0,i0,s0=load(u)
            assert np.array_equal(z0,h['z'+str(j)][index])
            assert np.array_equal(i0,h['i'+str(j)][index]) and s0==10
            assert abs(z0[8]-.999997)<1.e-12
            r=report(u)
            assert r['official'] and r['eligible']==v['eligible']
            if not r['eligible']:
                item['grades'].append(dict(at=b,key=u,eligible=False));continue
            audit=read(root/('independent_'+u+'.json'))
            assert r['score']==v['score']==audit['locked_score']
            err=abs(audit['independent_score']-r['score'])
            gap=abs(q['dense_score']-r['score'])
            assert err<1.e-10 and gap<1.e-10 and v['EPD']==12.5 and abs(v['EFL']-100.999997)<1.e-9
            item['grades'].append(dict(at=b,key=u,eligible=True,pair=v['glass'],score=r['score'],rank=v['rank'],
                audit=err,score_on_device_error=gap,sha256=sha256(Path('models/'+u+'.optiland.json').read_bytes()).hexdigest()))
        records.append(item)
    return records


def run(tag='r3panels',arms='mb'):
    data=[]
    for prefix in arms.split(','):
        for k,key in enumerate(KEYS):
            result=one('r3'+prefix+(''if k==0 else 'ABCDEF'[k-1]),key)
            data+=result
            print(key,[v['included_rank']for v in result],[v['grades'][-1].get('score')for v in result])
    checked=[v for row in data for v in row['grades']if v['eligible']]
    assert len(set(r['device']for r in data))==1
    summary=dict(cases=len(data),eligible=len(checked),total=3*len(data),
         requested=len(set(r['scheduled']for r in data)),iterations_per_arm=data[0]['scheduled'],
         largest_difference=max(v['audit']for v in checked),
         max_gpu_error=max(v['score_on_device_error']for v in checked),
         best=min(v['score']for v in checked))
    assert summary['requested']==1
    print(summary)
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(**summary,records=data),indent=2)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

