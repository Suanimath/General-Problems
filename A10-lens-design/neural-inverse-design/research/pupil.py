from pathlib import Path
import sys,json,time
import numpy as np
from guard import check
here=Path(__file__).resolve().parent
base=here.parents[1]/'L04/restore50'
sys.path.insert(0,str(base))
from verify import score,field,pupil,geometry,dense

def states():
    m=base/'mac-partial'
    return [json.loads((m/'initial.json').read_text())]+list(map(json.loads,(m/'steps.jsonl').read_text().splitlines()))

def run(dest):
    dest.mkdir(exist_ok=True)
    data=states()
    ref=np.array(data[0]['lens'])
    shift=pupil(ref)[1]
    t0=time.monotonic()
    for i,r in enumerate(data):
        path=dest/f'{i:02}.json'
        if path.exists(): continue
        check(dest,i,len(data),time.monotonic()-t0)
        a=np.array(r['lens'])
        record={}
        for fold in ([False,True] if i%2==0 else [True,False]):
            t=time.perf_counter()
            s=score(a,ref,fold=fold)
            record['fold' if fold else 'full']=dict(seconds=time.perf_counter()-t,**s)
        for n,m,fold in [(50,50,True),(50,66,True),(66,50,True),(100,50,False),(200,100,False)]:
            record[f'{n}x{m}']=[field(a,h,shift,n,m,.5,fold=fold) for h in (7,14,21)]
        path.with_suffix('.tmp').write_text(json.dumps(record,allow_nan=False))
        path.with_suffix('.tmp').replace(path)
    check(dest,len(data),len(data),time.monotonic()-t0)

def report(dest):
    rows=[json.loads(f.read_text()) for f in sorted(dest.glob('??.json'))]
    assert len(rows)==71
    print('max delta',max(abs(r['full']['loss']-r['fold']['loss']) for r in rows))
    print('count differences',sum(x['count']!=y['count'] for r in rows for x,y in zip(r['full']['fields'],r['fold']['fields'])))
    for k in ['full','fold']:
        print(k,np.median([r[k]['seconds'] for r in rows]))
    for ref in ['100x50','200x100']:
        for k in ['full','50x50','50x66','66x50']:
            errs=[]
            for r in rows:
                fs=r[k] if k!='full' else r[k]['fields'][1:]
                errs.append([np.mean([abs(x[q]-y[q]) if None not in (x[q],y[q]) else np.nan for x,y in zip(fs,r[ref])]) for q in ['area','rms_um']])
            print(ref,k,'median,mean,max,missing',np.nanmedian(errs,0),np.nanmean(errs,0),np.nanmax(errs,0),np.isnan(errs).sum(0))

if __name__=='__main__':
    dest=here/'results/Q'
    run(dest)
    report(dest)
