"""Official file-based verification plus an independent optical audit per arm."""
from r3_compare import *


def run(tag='r3direct'):
    data=np.load('models/'+tag+'.npz')
    index=json.loads(Path('runs/'+tag+'.json').read_text())
    keep={}
    results=[]
    for j,row in enumerate(index):
        m=row['index']
        z,i,s=[data[a][m]for a in ('z','i','s')]
        key=tuple(i)+tuple(z)
        if key not in keep:
            name=tag+str(j)
            save(name,z,i,s,5,0.)
            export(name)
            d=json.loads(Path('models/'+name+'.report.json').read_text())
            r=dict(name=name,ok=d['eligible'],score=d['score'],violations=d['violations'])
            assert d['official']
            if d['eligible']:
                audit(name)
                q=json.loads(Path('runs/independent_'+name+'.json').read_text())
                r.update(epd=q['EPD_mm'],efl=q['EFL_mm'],delta=q['delta'],score_independent=q['independent_score'])
                assert abs(q['EPD_mm']-12.5)<1.e-10 and abs(q['EFL_mm']-100.999997)<1.e-9
                if 'gpu_rms' in row:assert abs(row['gpu_rms']-20.*d['score']**.5)<1.e-7
            keep[key]=r
        results.append(dict(**row,**keep[key]))
    Path('runs/'+tag+'_official.json').write_text(json.dumps(results,indent=2)+'\n')
    print(tag,'verified',len(keep),'rows',len(index),'eligible',sum(t['ok']for t in results))


if __name__=='__main__':run(*sys.argv[1:])
