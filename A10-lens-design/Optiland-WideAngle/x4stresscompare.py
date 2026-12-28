"""Compare the direct CUDA diagnostic and the independent CPU Snell tracer."""
import numpy as np
from pathlib import Path
import hashlib,json,sys,csv

def run(dst,cpu,*groups):
    assert dst.startswith('x4')
    target=Path('runs/'+dst+'_cudacheck.json')
    assert not target.exists()
    by_cpu={}
    if cpu!='none':
        assert cpu.startswith('x4')
        ref=json.load(open('runs/'+cpu+'_fieldstress.json'))
        for r in ref['records']:
            for p in r['tests']:
                if p['passes']:by_cpu[(r['key'],p['index'])]=np.array(p['MTF'])[:,:,0]
    chunks=[];items={};sign={}
    for key in groups:
        assert key.startswith('x4')
        p=np.load('runs/'+key+'_cuda.npz')
        N=int(p['N']);names=p['names'];sha=p['sha256']
        assert str(p['precision'])=='FP64'and float(p['target_duty'])<=.15
        for k,r in zip(names,sha):
            digest=hashlib.sha256(Path('models/'+str(k)+'.optiland.json').read_bytes()).hexdigest()
            assert digest==r
            sign[str(k)]=str(r)
        chunks.append(dict(key=key,device=str(p['device']),N=N,first=int(p['first']),end=int(p['end']),
            target_duty=float(p['target_duty']),active_seconds=float(p['active_seconds']),pulsed_seconds=float(p['seconds']),
            raw_source=str(p['source']),kernel_sha256=str(p['kernel_sha256'])))
        for (n,u),m,value,ok,bad in zip(p['index'],p['M'],p['score'],p['passes'],p['flag']):
            key1=str(names[n]);j=int(u);k=(key1,N,j)
            if k in items:
                assert abs(items[k]['score']-value)<1.e-11
                continue
            row=dict(key=key1,N=N,index=j,score=float(value)if ok else None,
             minimum_mtf=float(np.min(m))if ok else None,pass_geometry_and_rays=bool(ok),invalid_flag=int(bad))
            if j<0:
                assert ok
                ref=json.load(open('runs/'+key1+'_'+str(N)+'.json'))
                e=float(np.max(abs(np.asarray(ref['mtf'])[:,:,0]-m)))
                assert e<1.e-8
                row.update(nominal_component_max_error=e,nominal_score_error=float(abs(value-ref['score'][0])))
            elif N==256 and (key1,j)in by_cpu:
                assert ok
                e=float(np.max(abs(by_cpu[(key1,j)]-m)))
                assert e<1.e-8
                row['stress_component_max_error']=e
            items[k]=row
    stats=[]
    for key,N in sorted(set(k[:2]for k in items)):
        rows=[v for (a,b,j),v in items.items()if (a,b)==(key,N)]
        nom=next((q for q in rows if q['index']==-1),None)
        panel=[q for q in rows if q['index']>=0]
        valid=[q for q in panel if q['pass_geometry_and_rays']]
        e=[q['stress_component_max_error']for q in valid if 'stress_component_max_error'in q]
        summary=dict(key=key,N=N,nominal=nom,samples=len(panel),passed=len(valid),compared_to_cpu=len(e),
            maximum_error_perturbed=max(e)if e else None)
        if valid and len(valid)==len(panel):
            V=np.array([r['score']for r in valid])
            summary.update(mean=float(V.mean()),minimum=float(V.min()),maximum=float(V.max()),
                median=float(np.median(V)),worst_index=valid[int(np.argmax(V))]['index'],
                q90=float(np.quantile(V,.90)),q99=float(np.quantile(V,.99)))
        stats.append(summary)
        print('checked',key,N,len(valid),len(panel),summary.get('mean'),summary.get('maximum'),max(e)if e else None,flush=True)
    if cpu!='none':assert sum(q['compared_to_cpu']for q in stats)>0
    doc=dict(sha256=sign,chunks=chunks,records=stats,scope='Independent FP64 diagnostic on physical surfaces, not a contest grade or a manufacturing yield estimate.')
    target.write_text(json.dumps(doc,indent=1)+'\n')
    with open('runs/'+dst+'_cudacheck.csv','w',newline='')as stream:
        w=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in items.values()for k in r)))
        w.writeheader();w.writerows(items.values())
if __name__=='__main__':run(*sys.argv[1:])

